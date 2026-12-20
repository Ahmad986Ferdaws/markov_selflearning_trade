"""The 10% regime floor of evaluate()'s selection is measured over all train days.

evaluate() (app/services/evaluation.py) lets a (window, k) config compete only
when at least two regimes "each hold >= 10% of train days". The shares it
compared came from _train_freq, which normalises over the days the window could
LABEL. A 400-day window on the pinned QQQ 3-year snapshot labels 126 of the 465
train days as {bull: 112, sideways: 14}: sideways is 11.1% of the labelled days
but 3.0% of the train days, and the config competed (and won) all the same.

The floor now scales each share by labelled / train days first. Offline and
deterministic: the pinned snapshot, no network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.services import evaluation
from app.services.evaluation import causal_states, evaluate

ROOT = Path(__file__).resolve().parent.parent
PINNED = ROOT / "data" / "snapshots" / "QQQ_3y.pkl"
FALLBACK_PREFIX = "No (window, k) produced >=2 well-represented regimes on train"
MIN_TRAIN = 60


def _history() -> pd.DataFrame:
    return pd.read_pickle(PINNED)


def test_the_premise_sideways_is_over_the_floor_of_labelled_days_but_under_it_of_train_days():
    history = _history()
    returns = history["Close"].astype(float).pct_change(fill_method=None).iloc[1:]
    split = int(len(returns) * 0.7)
    region = causal_states(returns, 400, 0.05)[MIN_TRAIN:split]

    labelled = [s for s in region if s is not None]
    assert len(region) == 465
    assert len(labelled) == 126
    assert labelled.count("sideways") == 14
    assert 14 / 126 > 0.10 > 14 / 465


def test_a_window_whose_second_regime_is_under_ten_percent_of_train_days_does_not_win():
    rep = evaluate(_history(), grid_windows=(10, 20, 30, 400), grid_k=(0.05,))

    assert rep.chosen_window != 400
    assert rep.chosen_window == 30
    assert not any(w.startswith(FALLBACK_PREFIX) for w in rep.warnings)


def test_alone_in_the_grid_that_window_is_reported_as_single_regime():
    rep = evaluate(_history(), grid_windows=(400,), grid_k=(0.05,))

    assert rep.chosen_window == 400
    assert len([w for w in rep.warnings if w.startswith(FALLBACK_PREFIX)]) == 1


def test_a_regime_at_exactly_ten_percent_of_train_days_counts_with_unlabelled_warm_up(monkeypatch):
    # 220 train days, 20 of them unlabelled warm-up, 22 bear: 22/220 is exactly
    # 10% and must count, although (22/200) * (200/220) < 0.10 in floating point.
    assert (22 / 200) * (200 / 220) < 0.10

    def _states(returns, window, k):
        states = [None] * len(returns)
        labels = ["bear"] * 22 + ["bull"] * 178
        for offset, label in enumerate(labels):
            states[MIN_TRAIN + 20 + offset] = label
        split = MIN_TRAIN + 220
        for i in range(split, len(returns)):
            states[i] = "bull" if i % 2 else "bear"
        return states

    monkeypatch.setattr(evaluation, "causal_states", _states)
    history = _history().iloc[: 401]  # 400 returns -> split 280 = MIN_TRAIN + 220

    rep = evaluate(history, grid_windows=(10,), grid_k=(0.05,))

    assert not any(w.startswith(FALLBACK_PREFIX) for w in rep.warnings)
