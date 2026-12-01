"""diagnose-cli's edge verdict must agree with the gate stored in the record.

The engine warns "barely beats persistence" when
`balanced_accuracy <= persistence_balanced + 0.02` (app/services/evaluation.py).
format_diagnosis used to decide "Positive edge" from `bal - pbal > 0.02`, a
different float expression: for a balanced accuracy of 0.80 + 0.02 (stored as
0.8200000000000001) the subtraction gives 0.02000000000000002, so the gate fired
and the narration of the same record still said "Positive edge".
"""

from __future__ import annotations

import pytest

from app.cli.diagnose import format_diagnosis

POSITIVE = "Positive edge over persistence"
WORSE = "WORSE than persistence"
NOISE = "No meaningful edge over persistence (within noise)."
IDENTICAL = "IDENTICAL to persistence"


def _record(pbal, bal, hit=0.9, per=0.9):
    return {"symbol": "X", "data_hash": "abc", "policies": [], "warnings": [],
            "accuracy": {"hit_rate": hit, "persistence_hit_rate": per,
                         "balanced_accuracy": bal, "persistence_balanced": pbal, "n": 100}}


def _engine_gate_fires(pbal, bal):
    """The comparison the engine stores a warning for, written the same way."""
    return bal <= pbal + 0.02


@pytest.mark.parametrize("bal", [0.82, 0.80 + 0.02])   # the second is 0.8200000000000001
def test_two_points_above_persistence_is_not_a_positive_edge(bal):
    assert _engine_gate_fires(0.80, bal)             # the record carries the gate's warning
    out = format_diagnosis(_record(0.80, bal))
    assert NOISE in out
    assert POSITIVE not in out


def test_three_points_above_persistence_is_a_positive_edge():
    out = format_diagnosis(_record(0.80, 0.83))
    assert POSITIVE in out
    assert NOISE not in out and WORSE not in out and IDENTICAL not in out


def test_two_points_below_persistence_is_not_called_worse():
    out = format_diagnosis(_record(0.80, 0.78))
    assert WORSE not in out
    assert NOISE in out


def test_three_points_below_persistence_is_called_worse():
    out = format_diagnosis(_record(0.80, 0.77))
    assert WORSE in out
    assert NOISE not in out and POSITIVE not in out


def test_equal_values_with_equal_hit_rates_are_identical():
    out = format_diagnosis(_record(0.80, 0.80, hit=0.9, per=0.9))
    assert IDENTICAL in out
    assert POSITIVE not in out and WORSE not in out and NOISE not in out


def test_the_printed_edge_is_still_the_plain_difference():
    out = format_diagnosis(_record(0.80, 0.83, hit=0.91, per=0.90))
    assert "edge (hit)           +1.0000%" in out
    assert "edge (balanced)      +3.0000%" in out


_GRID = [round(0.30 + 0.05 * i, 2) for i in range(13)]          # 0.30, 0.35 .. 0.90
_PAIRS = [(pbal, round(pbal + 0.01 * step, 2)) for pbal in _GRID for step in (-3, 0, 1, 2, 3)]


@pytest.mark.parametrize("pbal, bal", _PAIRS)
def test_positive_edge_appears_exactly_when_the_engine_gate_is_silent(pbal, bal):
    out = format_diagnosis(_record(pbal, bal))
    assert (POSITIVE in out) == (not _engine_gate_fires(pbal, bal))
