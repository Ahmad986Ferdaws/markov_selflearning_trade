"""The constant-regime gate of the DAILY evaluate() (app/services/evaluation.py):
when the traded test window holds at most one distinct regime, the caveat
"Constant-regime test window: comparison not meaningful." is appended.

tests/test_metrics_correctness.py asserts the same sentence for the legacy
comparison's _validate_report; this file pins the daily engine's own gate. A
test window that is all one regime warns exactly once, a single day of a
second regime is enough to silence it, and a window with no labelled day at
all (zero regimes) warns too.

Offline and deterministic: a seeded 402-close random walk gives 401 returns,
so the default train_frac of 0.7 puts the split at 280 and the walk trades
days 280..399 — 120 test days. The labels are hand-built (causal_states is
monkeypatched).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

N_RETURNS = 401
SPLIT = 280            # int(401 * 0.7)
TEST_DAYS = 120        # traded days 280..399
GATE = "Constant-regime test window: comparison not meaningful."


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(83)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N_RETURNS + 1)))
    return pd.DataFrame({"Close": closes},
                        index=pd.bdate_range("2019-01-01", periods=N_RETURNS + 1))


def _train_labels() -> list[str]:
    return ["bull" if i % 2 == 0 else "bear" for i in range(SPLIT)]


def _bull_then_bear(bull_test_days: int) -> list[str]:
    """Alternating bull/bear over train, then `bull_test_days` bull and bear after."""
    return (_train_labels() + ["bull"] * bull_test_days
            + ["bear"] * (N_RETURNS - SPLIT - bull_test_days))


def _evaluate_with(monkeypatch, labels: list):
    assert len(labels) == N_RETURNS
    monkeypatch.setattr(evaluation, "causal_states", lambda returns, window, k: list(labels))
    return evaluate(_frame(), grid_windows=(10,), grid_k=(0.5,))


def test_an_all_bull_test_window_warns_exactly_once(monkeypatch):
    rep = _evaluate_with(monkeypatch, _bull_then_bear(N_RETURNS - SPLIT))

    assert rep.accuracy.n == TEST_DAYS
    assert rep.regime_mix == {"bull": 1.0}
    assert rep.warnings.count(GATE) == 1


def test_one_day_of_a_second_regime_silences_the_gate(monkeypatch):
    rep = _evaluate_with(monkeypatch, _bull_then_bear(TEST_DAYS - 1))

    assert rep.regime_mix == {"bull": 119 / 120, "bear": 1 / 120}
    assert GATE not in rep.warnings


def test_a_test_window_with_no_labelled_day_also_warns(monkeypatch):
    rep = _evaluate_with(monkeypatch, _train_labels() + [None] * (N_RETURNS - SPLIT))

    assert rep.regime_mix == {}
    assert rep.accuracy.n == 0
    assert rep.warnings.count(GATE) == 1
