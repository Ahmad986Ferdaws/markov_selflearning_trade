"""The naive-majority gate of evaluate() (app/services/evaluation.py): when the
model's held-out hit-rate is less than OR EQUAL TO the hit-rate of always
predicting the training-majority regime, a caveat is appended that starts
"Model does NOT beat the naive (majority) predictor on test".

Pinned here: the comparison is inclusive (a tie with the naive rate still
warns), one ulp above the naive rate does not warn, and the gate only appends —
both policy rows are still reported.

Offline and deterministic: the same seeded random walk as
tests/test_agent_low_confidence_gate.py, with _accuracy wrapped so that only
the held-out call (the one evaluate() passes cur_idx to) has its hit-rates
replaced. The train-side selection calls pass through untouched.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

GATE_PREFIX = "Model does NOT beat the naive (majority) predictor"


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


def test_a_tie_with_the_naive_hit_rate_still_warns_once(monkeypatch):
    rep = _evaluate_with_test_accuracy(monkeypatch, hit_rate=0.5, naive_hit_rate=0.5)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith(
        "Model does NOT beat the naive (majority) predictor on test "
        "(model 50.0% vs naive 50.0%)."
    )
    assert hits[0].endswith("This is a valid, honest finding.")
    assert (rep.accuracy.hit_rate, rep.accuracy.naive_hit_rate) == (0.5, 0.5)


def test_a_hit_rate_below_the_naive_rate_warns(monkeypatch):
    rep = _evaluate_with_test_accuracy(monkeypatch, hit_rate=0.4, naive_hit_rate=0.5)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert "(model 40.0% vs naive 50.0%)" in hits[0]


def test_one_ulp_above_the_naive_hit_rate_does_not_warn(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, hit_rate=math.nextafter(0.5, 1.0), naive_hit_rate=0.5)

    assert rep.accuracy.hit_rate > rep.accuracy.naive_hit_rate
    assert _gate_hits(rep) == []


def test_the_gate_only_appends_both_policy_rows_are_still_reported(monkeypatch):
    rep = _evaluate_with_test_accuracy(monkeypatch, hit_rate=0.4, naive_hit_rate=0.5)

    assert len(_gate_hits(rep)) == 1
    assert [p.name for p in rep.policies] == ["baseline", "buy_hold"]
    assert rep.accuracy.n == 119
