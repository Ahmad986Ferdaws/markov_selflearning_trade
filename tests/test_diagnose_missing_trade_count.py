"""diagnose-cli prints a missing trade count as n/a, not as 0.

as_run_record (app/cli/diagnose.py) says a policy row is "narrated from its
own numbers or not at all" and lets `num_trades` be absent, but
format_diagnosis then printed "trades 0" for a row that carried no count:
a policy that never traded and a policy whose count was not recorded read
the same. A recorded 0 still prints as 0.
"""

from __future__ import annotations

from app.cli.diagnose import format_diagnosis


def _record(policy: dict) -> dict:
    return {"symbol": "X", "data_hash": "abc", "policies": [policy], "warnings": [],
            "accuracy": {"hit_rate": 0.9, "persistence_hit_rate": 0.9,
                         "balanced_accuracy": 0.8, "persistence_balanced": 0.8, "n": 100}}


def _policy_row(out: str) -> str:
    [row] = [line for line in out.splitlines() if line.startswith("  baseline ")]
    return row


def test_a_policy_row_without_num_trades_is_narrated_as_na():
    out = format_diagnosis(_record({"name": "baseline", "total_return": 0.1, "sharpe": 1.0}))

    assert _policy_row(out) == "  baseline     return   +10.0%   sharpe  +1.00   trades n/a"


def test_a_recorded_zero_trade_count_still_prints_zero():
    out = format_diagnosis(_record(
        {"name": "baseline", "total_return": 0.1, "sharpe": 1.0, "num_trades": 0}))

    assert _policy_row(out) == "  baseline     return   +10.0%   sharpe  +1.00   trades 0"
    assert "n/a" not in out


def test_a_recorded_trade_count_is_printed_as_given():
    out = format_diagnosis(_record(
        {"name": "baseline", "total_return": 0.1, "sharpe": 1.0, "num_trades": 7}))

    assert _policy_row(out).endswith("trades 7")
