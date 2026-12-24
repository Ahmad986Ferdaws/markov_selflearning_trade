"""The WORSE-than-persistence gate starts strictly below two points, in both places.

evaluate() (app/services/evaluation.py) appends "Markov model is WORSE than
persistence" when `balanced_accuracy < persistence_balanced - 0.02`, and its
comment says the margin mirrors diagnose-cli's WORSE verdict
(app/cli/diagnose.py). tests/test_gate_worse_than_persistence.py tries five
points below, one point below and a tie, so turning `<` into `<=` in either
file left the whole suite green. Pinned here: exactly two points below is not
called worse, and the next float below that is.

Offline and deterministic: the seeded walk and _accuracy wrapper of
tests/test_gate_worse_than_persistence.py, replacing only the held-out call's
balanced accuracies; the diagnose half formats a hand-built record.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.cli.diagnose import format_diagnosis
from app.services.evaluation import evaluate

WORSE_PREFIX = "Markov model is WORSE than persistence"
BARELY_PREFIX = "Markov model barely beats persistence"
DIAGNOSE_WORSE = "WORSE than persistence"
DIAGNOSE_NOISE = "No meaningful edge"

PERSISTENCE = 0.50
EDGE = 0.48
JUST_BELOW_EDGE = math.nextafter(EDGE, 0.0)


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _evaluate_with_test_accuracy(monkeypatch, **overrides):
    """Run evaluate() with fields of the held-out AccuracyMetrics replaced."""
    real_accuracy = evaluation._accuracy

    def wrapped(pred_probs, actual_idx, train_freq, cur_idx=None, **kwargs):
        result = real_accuracy(pred_probs, actual_idx, train_freq, cur_idx, **kwargs)
        if cur_idx is None:            # a train-side selection call
            return result
        return dataclasses.replace(result, **overrides)

    monkeypatch.setattr(evaluation, "_accuracy", wrapped)
    return evaluate(_frame())


def _hits(report, prefix: str) -> list[str]:
    return [w for w in report.warnings if w.startswith(prefix)]


def _record(bal: float) -> dict:
    return {"symbol": "X", "data_hash": "abc", "policies": [], "warnings": [],
            "accuracy": {"hit_rate": 0.9, "persistence_hit_rate": 0.9,
                         "balanced_accuracy": bal, "persistence_balanced": PERSISTENCE,
                         "n": 100}}


def test_two_points_below_fifty_percent_is_exactly_the_double_forty_eight_percent():
    assert PERSISTENCE - 0.02 == EDGE
    assert JUST_BELOW_EDGE < EDGE


def test_exactly_two_points_below_persistence_is_not_called_worse_by_the_engine(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=EDGE, persistence_balanced=PERSISTENCE)

    assert _hits(rep, WORSE_PREFIX) == []
    assert len(_hits(rep, BARELY_PREFIX)) == 1


def test_the_next_float_below_two_points_under_is_called_worse_by_the_engine(monkeypatch):
    rep = _evaluate_with_test_accuracy(
        monkeypatch, balanced_accuracy=JUST_BELOW_EDGE, persistence_balanced=PERSISTENCE)

    assert len(_hits(rep, WORSE_PREFIX)) == 1
    assert len(_hits(rep, BARELY_PREFIX)) == 1


def test_exactly_two_points_below_persistence_is_not_called_worse_by_diagnose_cli():
    out = format_diagnosis(_record(EDGE))

    assert DIAGNOSE_NOISE in out
    assert DIAGNOSE_WORSE not in out


def test_the_next_float_below_two_points_under_is_called_worse_by_diagnose_cli():
    out = format_diagnosis(_record(JUST_BELOW_EDGE))

    assert DIAGNOSE_WORSE in out
    assert DIAGNOSE_NOISE not in out
