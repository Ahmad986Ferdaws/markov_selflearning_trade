"""The train-side selection of evaluate() (app/services/evaluation.py). Only a
(window, k) config whose train region holds at least two regimes at >= 10% of
its days each may compete; when no config qualifies, evaluate() falls back to
the least-collapsed one (smallest majority share) and appends a caveat that
starts "No (window, k) produced >=2 well-represented regimes on train".

The rest of the suite reaches this code only through pinned BTC output, where
the fallback never runs. Pinned here: the floor is 10% and inclusive (22 of 220
train days qualifies, 21 does not), the fallback picks the config with the
smallest majority share whichever grid position it is in, the caveat's wording,
and that the shares are taken over the walked train region [min_train, split)
— the 60 warm-up labels are all 'bear' and must not count.

Offline and deterministic: 401 seeded closes give 400 returns, so the default
train_frac of 0.7 and min_train of 60 make the train region 220 days long, and
22/220 is exactly the double 0.1. The labels are hand-built per window
(causal_states is monkeypatched).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

N_RETURNS = 400
MIN_TRAIN = 60
SPLIT = 280                      # int(400 * 0.7)
TRAIN_DAYS = SPLIT - MIN_TRAIN   # 220
FALLBACK_PREFIX = "No (window, k) produced >=2 well-represented regimes on train"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(86)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N_RETURNS + 1)))
    return pd.DataFrame({"Close": closes},
                        index=pd.bdate_range("2019-01-01", periods=N_RETURNS + 1))


def _labels(train_bears: int) -> list[str]:
    """60 warm-up 'bear', a 220-day train region that is 'bull' except for
    `train_bears` evenly spread 'bear' days, then a bull,bull,bull,bull,bear test region."""
    train = ["bull"] * TRAIN_DAYS
    for i in range(train_bears):
        train[(i * TRAIN_DAYS) // train_bears] = "bear"
    assert train.count("bear") == train_bears
    test = [("bear" if i % 5 == 4 else "bull") for i in range(N_RETURNS - SPLIT)]
    return ["bear"] * MIN_TRAIN + train + test


def _evaluate_with(monkeypatch, bears_by_window: dict[int, int]):
    labels = {window: _labels(bears) for window, bears in bears_by_window.items()}
    monkeypatch.setattr(evaluation, "causal_states",
                        lambda returns, window, k: list(labels[window]))
    return evaluate(_frame(), grid_windows=tuple(bears_by_window), grid_k=(0.5,))


def _fallback_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(FALLBACK_PREFIX)]


def test_a_second_regime_at_exactly_ten_percent_of_train_days_competes_normally(monkeypatch):
    assert 22 / TRAIN_DAYS == 0.10

    rep = _evaluate_with(monkeypatch, {10: 22})

    assert rep.train_size == TRAIN_DAYS
    assert rep.chosen_window == 10
    assert not any("single-regime" in w for w in rep.warnings)


def test_one_day_short_of_ten_percent_falls_back_with_the_single_regime_caveat(monkeypatch):
    rep = _evaluate_with(monkeypatch, {10: 21})

    hits = _fallback_hits(rep)
    assert len(hits) == 1
    assert "effectively single-regime at these thresholds" in hits[0]
    assert hits[0].endswith("(a valid finding).")
    assert rep.chosen_window == 10


def test_the_fallback_reports_the_least_collapsed_config(monkeypatch):
    rep = _evaluate_with(monkeypatch, {10: 11, 20: 20})

    assert len(_fallback_hits(rep)) == 1
    assert rep.chosen_window == 20           # majority share 200/220 beats 209/220


def test_the_fallback_choice_does_not_depend_on_grid_order(monkeypatch):
    rep = _evaluate_with(monkeypatch, {10: 20, 20: 11})

    assert len(_fallback_hits(rep)) == 1
    assert rep.chosen_window == 10
