"""The persistence gate of evaluate() (app/services/evaluation.py), the headline
honesty gate: when the model's held-out balanced accuracy is not more than two
points above the balanced accuracy of "tomorrow's regime = today's", a caveat
is appended that starts "Markov model barely beats persistence".

The rest of the suite only meets this gate on data where the model and
persistence score the same, which leaves the margin itself unpinned. Pinned
here: the margin is +0.02 and its edge is inclusive. Exactly two points above
persistence still warns, one point above warns (strictly better, but inside
the margin), one ulp past the edge and three points above do not.

Offline and deterministic: the same seeded random walk as
tests/test_agent_low_confidence_gate.py, with _accuracy wrapped so that only
the held-out call (the one evaluate() passes cur_idx to) has its balanced
accuracies replaced. The train-side selection calls pass through untouched.
0.50 + 0.02 == 0.52 exactly in binary64, which is what puts 0.52 on the edge.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

GATE_PREFIX = "Markov model barely beats persistence"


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


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(GATE_PREFIX)]


def test_the_edge_value_is_an_exact_float_sum():
    assert 0.50 + 0.02 == 0.52


def test_exactly_two_points_above_persistence_still_warns(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.52, persistence_balanced=0.50)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert "balanced-acc 52.0% vs persistence 50.0%" in hits[0]


def test_one_point_above_persistence_warns_although_strictly_better(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.51, persistence_balanced=0.50)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert "balanced-acc 51.0% vs persistence 50.0%" in hits[0]


def test_one_ulp_past_the_two_point_margin_does_not_warn(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=math.nextafter(0.52, 1.0), persistence_balanced=0.50)

    assert rep.accuracy.balanced_accuracy > 0.52
    assert _gate_hits(rep) == []


def test_three_points_above_persistence_does_not_warn(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=0.53, persistence_balanced=0.50)

    assert _gate_hits(rep) == []
    assert rep.accuracy.n == 119
