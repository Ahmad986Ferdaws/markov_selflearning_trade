"""evaluate() says so when the model is WORSE than persistence, not only that it barely beats it.

The persistence gate of app/services/evaluation.py prints "Markov model barely
beats persistence" whether the model is two points ahead or seventeen behind.
A separate gate now appends "Markov model is WORSE than persistence" when the
held-out balanced accuracy is more than two points BELOW persistence, the same
margin diagnose-cli already uses for its WORSE verdict. The existing caveat is
kept verbatim and still fires in that case.

Offline and deterministic: the seeded walk and _accuracy wrapper of
tests/test_gate_persistence_margin.py, replacing only the held-out call's
balanced accuracies.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

WORSE_PREFIX = "Markov model is WORSE than persistence"
BARELY_PREFIX = "Markov model barely beats persistence"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _evaluate_with_test_accuracy(monkeypatch, **overrides):
    """Run evaluate() with fields of the held-out AccuracyMetrics replaced."""
    real_accuracy = evaluation._accuracy

    def wrapped(pred_probs, actual_idx, train_freq, cur_idx=None):
        result = real_accuracy(pred_probs, actual_idx, train_freq, cur_idx)
        if cur_idx is None:            # a train-side selection call
            return result
        return dataclasses.replace(result, **overrides)

    monkeypatch.setattr(evaluation, "_accuracy", wrapped)
    return evaluate(_frame())


def _hits(report, prefix: str) -> list[str]:
    return [w for w in report.warnings if w.startswith(prefix)]


def test_five_points_below_persistence_warns_worse_and_keeps_the_barely_beats_caveat(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.45, persistence_balanced=0.50)

    worse = _hits(rep, WORSE_PREFIX)
    assert len(worse) == 1
    assert "balanced-acc 45.0% vs persistence 50.0%" in worse[0]
    assert worse[0].endswith(
        'The "barely beats" note above does not apply: the model scored below the '
        "persistence bar on balanced accuracy. A few days in a rare class can move this "
        "figure, so check the counts before reading its size.")
    assert "not noise" not in worse[0]
    assert len(_hits(rep, BARELY_PREFIX)) == 1


def test_one_point_below_persistence_is_within_the_margin_and_not_called_worse(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.49, persistence_balanced=0.50)

    assert _hits(rep, WORSE_PREFIX) == []
    assert len(_hits(rep, BARELY_PREFIX)) == 1


def test_a_tie_with_persistence_is_not_called_worse(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.50, persistence_balanced=0.50)

    assert _hits(rep, WORSE_PREFIX) == []
