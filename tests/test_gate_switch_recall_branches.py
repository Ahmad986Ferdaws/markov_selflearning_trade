"""Gate 7 of evaluate() (app/services/evaluation.py): when the regime changed on
at least one held-out day and the model's recall on those switch days is
exactly zero, a caveat says that all its accuracy is stay-day credit. The
wording has two branches — the model never predicted a change at all, or it
predicted changes and missed every real one.

tests/test_instrument_validation.py keeps the real-data pin of the "never
predicted a regime change" wording on the BTC snapshot. Pinned here: the
"tried and missed" branch, the choice between the two branches (zero switch
attempts or not), the zero-recall condition itself (a recall of 0.01 is not
zero), and that no switch days means no caveat.

Offline and deterministic: the same seeded random walk as
tests/test_agent_low_confidence_gate.py, with _accuracy wrapped so that only
the held-out call (the one evaluate() passes cur_idx to) has its switch-day
fields replaced. The train-side selection calls pass through untouched.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

STAY_DAY = "stay-day credit"        # both branches of the gate say this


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
    return [w for w in report.warnings if STAY_DAY in w]


def test_switch_attempts_that_all_missed_get_the_tried_and_missed_wording(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, n_switch=5, switch_recall=0.0, switch_attempts=3)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith(
        "The model predicted a change on 3 day(s) and got 0 of 5 actual changes right")
    assert hits[0].endswith("A hit-rate earned only on stay days is persistence, restated.")
    assert not any("never predicted" in w for w in rep.warnings)


def test_zero_switch_attempts_get_the_never_predicted_wording(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, n_switch=5, switch_recall=0.0, switch_attempts=0)

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith(
        "The model never predicted a regime change (0 switch attempts over 119 days)")
    assert "scored 0/5" in hits[0]
    assert not any("predicted a change on" in w for w in rep.warnings)


def test_a_switch_recall_of_one_percent_is_not_zero_recall(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, n_switch=5, switch_recall=0.01, switch_attempts=3)

    assert _gate_hits(rep) == []


def test_a_small_recall_with_zero_attempts_does_not_warn_either(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, n_switch=5, switch_recall=0.01, switch_attempts=0)

    assert _gate_hits(rep) == []


def test_no_switch_days_means_no_stay_day_caveat(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, n_switch=0, switch_recall=0.0, switch_attempts=0)

    assert _gate_hits(rep) == []
    assert rep.accuracy.n == 119
