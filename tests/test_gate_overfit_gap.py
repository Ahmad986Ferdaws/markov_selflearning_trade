"""The overfit gate of evaluate() (app/services/evaluation.py): when the chosen
config's train balanced accuracy is more than ten points above the held-out
balanced accuracy, a caveat is appended that starts "Possible overfit: train
balanced-acc" and ends "(gap > 10pp).".

Pinned here: a gap of 12.5 points warns once, a gap of 6.25 points does not,
no gap does not, and a test score ABOVE the train score does not (the gate is
one-sided: train minus test, never the absolute difference).

Offline and deterministic: the same seeded random walk as
tests/test_agent_low_confidence_gate.py. The train score t is read from an
unpatched run; then _accuracy is wrapped so that only the held-out call (the
one evaluate() passes cur_idx to) has its balanced accuracy replaced, which
leaves the train-side selection, and so t, untouched. The offsets 0.125 and
0.0625 are exact in binary, so no float rounding sits on the 0.10 edge.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

GATE_PREFIX = "Possible overfit"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


@pytest.fixture
def train_score() -> float:
    """train_best_score of the unpatched run: what the gate compares against."""
    return evaluate(_frame()).train_best_score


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


def test_a_gap_of_twelve_and_a_half_points_warns_once(monkeypatch, train_score):
    rep = _evaluate_with_test_accuracy(monkeypatch, balanced_accuracy=train_score - 0.125)

    assert rep.train_best_score == train_score      # the selection was not disturbed
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Possible overfit: train balanced-acc")
    assert hits[0].endswith("(gap > 10pp).")
    assert hits[0] == (
        f"Possible overfit: train balanced-acc {train_score:.1%} vs test "
        f"{train_score - 0.125:.1%} (gap > 10pp)."
    )


def test_a_gap_of_six_and_a_quarter_points_does_not_warn(monkeypatch, train_score):
    rep = _evaluate_with_test_accuracy(monkeypatch, balanced_accuracy=train_score - 0.0625)

    assert rep.train_best_score == train_score
    assert _gate_hits(rep) == []


def test_no_gap_does_not_warn(monkeypatch, train_score):
    rep = _evaluate_with_test_accuracy(monkeypatch, balanced_accuracy=train_score)

    assert _gate_hits(rep) == []


def test_a_test_score_above_the_train_score_does_not_warn(monkeypatch, train_score):
    rep = _evaluate_with_test_accuracy(monkeypatch, balanced_accuracy=train_score + 0.2)

    assert rep.accuracy.balanced_accuracy > rep.train_best_score
    assert _gate_hits(rep) == []
