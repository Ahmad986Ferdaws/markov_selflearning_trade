"""The first honesty gate of evaluate() (app/services/evaluation.py): when one
regime is strictly more than 80% of the traded test days, a caveat is appended
that reads "Regime mix imbalanced: '<regime>' is NN% of test days (>80%).".

Pinned here: the threshold is 0.80 and the comparison is strict. Exactly 80%
(96 of 120 test days) does not warn, 81% (97 of 120) warns once with the exact
wording, and 79% (95 of 120) does not.

Offline and deterministic: a seeded 402-close random walk gives 401 returns,
so the default train_frac of 0.7 puts the split at 280 and the walk trades
days 280..399 — 120 test days. The labels are hand-built (causal_states is
monkeypatched), which is the only way to sit a regime share on the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

N_RETURNS = 401
SPLIT = 280            # int(401 * 0.7)
TEST_DAYS = 120        # traded days 280..399
GATE_PREFIX = "Regime mix imbalanced"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(79)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N_RETURNS + 1)))
    return pd.DataFrame({"Close": closes},
                        index=pd.bdate_range("2019-01-01", periods=N_RETURNS + 1))


def _labels(bull_test_days: int) -> list[str]:
    """Alternating bull/bear over train, then `bull_test_days` bull and bear after."""
    train = ["bull" if i % 2 == 0 else "bear" for i in range(SPLIT)]
    test = ["bull"] * bull_test_days + ["bear"] * (N_RETURNS - SPLIT - bull_test_days)
    return train + test


def _evaluate_with(monkeypatch, bull_test_days: int):
    labels = _labels(bull_test_days)
    monkeypatch.setattr(evaluation, "causal_states", lambda returns, window, k: list(labels))
    return evaluate(_frame(), grid_windows=(10,), grid_k=(0.5,))


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(GATE_PREFIX)]


def test_the_harness_trades_exactly_120_test_days(monkeypatch):
    rep = _evaluate_with(monkeypatch, 96)

    assert rep.accuracy.n == TEST_DAYS
    assert rep.train_size == SPLIT - 60


def test_exactly_80_percent_of_test_days_in_one_regime_does_not_warn(monkeypatch):
    rep = _evaluate_with(monkeypatch, 96)

    assert rep.regime_mix == {"bull": 0.8, "bear": 0.2}
    assert _gate_hits(rep) == []


def test_81_percent_of_test_days_in_one_regime_warns_once_with_the_exact_wording(monkeypatch):
    rep = _evaluate_with(monkeypatch, 97)

    assert _gate_hits(rep) == ["Regime mix imbalanced: 'bull' is 81% of test days (>80%)."]


def test_79_percent_of_test_days_in_one_regime_does_not_warn(monkeypatch):
    rep = _evaluate_with(monkeypatch, 95)

    assert rep.regime_mix["bull"] == 95 / 120
    assert _gate_hits(rep) == []
