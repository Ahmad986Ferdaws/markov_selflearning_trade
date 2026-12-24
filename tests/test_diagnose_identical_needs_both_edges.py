"""diagnose-cli says IDENTICAL to persistence only when BOTH edges are zero.

format_diagnosis (app/cli/diagnose.py) prints "IDENTICAL to persistence ...
the high hit-rate is persistence, not skill" when the hit-rate edge and the
balanced-accuracy edge are both within 1e-9 of zero. The suite had a tie on
both and a balanced edge with equal hit-rates, never a balanced tie with
unequal hit-rates, so dropping the hit-rate half of the condition left every
test green. That case is real (two predictors can share per-class recall and
differ in raw hits), and the verdict would then sit beside a printed non-zero
"edge (hit)".

Offline: hand-built records, the builder of
tests/test_diagnose_edge_verdict_boundaries.py.
"""

from __future__ import annotations

from app.cli.diagnose import format_diagnosis

NOISE = "No meaningful edge over persistence (within noise)."
IDENTICAL = "IDENTICAL to persistence"


def _record(pbal, bal, hit=0.9, per=0.9):
    return {"symbol": "X", "data_hash": "abc", "policies": [], "warnings": [],
            "accuracy": {"hit_rate": hit, "persistence_hit_rate": per,
                         "balanced_accuracy": bal, "persistence_balanced": pbal, "n": 100}}


def test_a_balanced_tie_with_a_one_point_hit_rate_edge_is_not_identical():
    out = format_diagnosis(_record(0.8, 0.8, hit=0.91, per=0.90))

    assert IDENTICAL not in out
    assert NOISE in out
    assert "edge (hit)           +1.0000%" in out


def test_a_hit_rate_tie_with_a_one_point_balanced_edge_is_not_identical():
    out = format_diagnosis(_record(0.8, 0.81, hit=0.90, per=0.90))

    assert IDENTICAL not in out
    assert NOISE in out


def test_a_tie_on_both_edges_is_identical():
    out = format_diagnosis(_record(0.8, 0.8, hit=0.9, per=0.9))

    assert IDENTICAL in out
    assert NOISE not in out


def test_a_hit_rate_edge_inside_the_tolerance_still_counts_as_a_tie():
    hit = 0.9 + 5e-10
    assert 0 < hit - 0.9 < 1e-9

    out = format_diagnosis(_record(0.8, 0.8, hit=hit, per=0.9))

    assert IDENTICAL in out
    assert NOISE not in out
