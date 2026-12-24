"""diagnose-cli no longer calls a WORSE-than-persistence edge "a real negative result".

The engine's own WORSE gate (app/services/evaluation.py) withdrew the claim
that such a result is "a real negative result, not noise": a balanced
accuracy can swing by many points on a class of two or three days. Its
warning now says "A few days in a rare class can move this figure, so check
the counts before reading its size." format_diagnosis (app/cli/diagnose.py)
kept the old claim, so the diagnosis of one record printed both. The verdict
now states what was measured and carries the same caution.

Offline: a hand-built record, and the committed early-BTC robustness record
whose bear class is two days.
"""

from __future__ import annotations

from pathlib import Path

from app.cli.diagnose import format_diagnosis, load_run_record

EARLY_BTC = Path("results/robustness/BTC-USD:early.json")


def _record() -> dict:
    return {"symbol": "X", "data_hash": "abc", "policies": [], "warnings": [],
            "accuracy": {"hit_rate": 0.6, "persistence_hit_rate": 0.7,
                         "balanced_accuracy": 0.40, "persistence_balanced": 0.567, "n": 40}}


def _assert_worse_without_the_withdrawn_claim(out: str) -> None:
    assert "WORSE than persistence" in out
    assert "rare class" in out
    assert "real negative result" not in out
    assert "not noise" not in out


def test_a_worse_verdict_points_at_the_counts_and_not_at_a_real_negative_result():
    _assert_worse_without_the_withdrawn_claim(format_diagnosis(_record()))


def test_the_worse_verdict_reads_as_two_whole_lines():
    lines = format_diagnosis(_record()).splitlines()

    start = lines.index("  -> WORSE than persistence: the model scored below the trivial bar "
                        "on balanced accuracy.")
    assert lines[start + 1] == ("     A few days in a rare class can move this figure; "
                                "check the counts before reading its size.")


def test_the_committed_early_btc_record_gets_the_same_wording():
    _assert_worse_without_the_withdrawn_claim(format_diagnosis(load_run_record(EARLY_BTC)))
