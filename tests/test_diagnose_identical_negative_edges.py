"""diagnose-cli does not call a model BELOW persistence 'IDENTICAL' to it.

format_diagnosis (app/cli/diagnose.py) says "IDENTICAL to persistence" when
abs(edge_hit) and abs(edge_bal) are both under 1e-9.
tests/test_diagnose_identical_needs_both_edges.py has a balanced tie with a
hit-rate ABOVE persistence, never below, so dropping the abs() around the
hit-rate edge left every test green: a model one point under the trivial bar on
raw hits would then be told its "high hit-rate is persistence, not skill" next
to a printed negative edge. The second case is the same thing on the balanced
side.

Offline: hand-built records, the builder of
tests/test_diagnose_identical_needs_both_edges.py.
"""

from __future__ import annotations

from app.cli.diagnose import format_diagnosis

NOISE = "No meaningful edge over persistence (within noise)."
IDENTICAL = "IDENTICAL to persistence"


def _record(pbal, bal, hit=0.9, per=0.9):
    return {"symbol": "X", "data_hash": "abc", "policies": [], "warnings": [],
            "accuracy": {"hit_rate": hit, "persistence_hit_rate": per,
                         "balanced_accuracy": bal, "persistence_balanced": pbal, "n": 100}}


def test_a_balanced_tie_with_a_hit_rate_one_point_below_persistence_is_not_identical():
    out = format_diagnosis(_record(0.8, 0.8, hit=0.89, per=0.90))

    assert IDENTICAL not in out
    assert NOISE in out
    assert "edge (hit)           -1.0000%" in out


def test_a_hit_rate_tie_with_a_balanced_accuracy_one_point_below_is_not_identical():
    out = format_diagnosis(_record(0.8, 0.79, hit=0.90, per=0.90))

    assert IDENTICAL not in out
    assert NOISE in out
    assert "edge (balanced)      -1.0000%" in out
