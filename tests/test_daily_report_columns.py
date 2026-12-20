"""Every number format_daily_report prints sits in its own column and field.

tests/test_report_formatting.py pins the fallbacks and the structure of the
report (app/services/evaluation.py), and the CI receipt greps only the
hit-rate lines. Printing the max drawdown in the Sharpe column, or the test
score as "train best balanced-acc", therefore failed nothing. Here every
value is distinct, so a number in the wrong place cannot pass by coincidence.
"""

from __future__ import annotations

from app.services.evaluation import (
    AccuracyMetrics,
    DailyReport,
    PolicyResult,
    format_daily_report,
)


def _report() -> DailyReport:
    return DailyReport(
        symbol="SYN", chosen_window=20, chosen_k=0.5, train_size=100, test_size=40,
        regime_mix={"sideways": 0.6, "bull": 0.4},
        accuracy=AccuracyMetrics(
            hit_rate=0.91, balanced_accuracy=0.82, log_loss=0.312,
            naive_hit_rate=0.73, naive_balanced=0.54, naive_log_loss=0.946,
            persistence_hit_rate=0.67, persistence_balanced=0.58,
            n=40, n_switch=4, switch_recall=0.25, switch_attempts=6),
        policies=[PolicyResult("baseline", -0.11, -0.52, -0.23, 3, 0.024),
                  PolicyResult("buy_hold", 0.31, 1.47, -0.08, 1, 0.008)],
        train_best_score=0.85, data_hash="abcdef0123456789", warnings=[],
    )


def _lines() -> list[str]:
    return format_daily_report(_report()).splitlines()


def _after(lines: list[str], header: str, count: int) -> list[str]:
    start = lines.index(header) + 1
    return lines[start:start + count]


def test_each_policy_row_follows_the_header_column_for_column():
    header, baseline, buy_hold = _after(_lines(), "--- Trading (test, net of costs) ---", 3)

    assert header.split() == ["Policy", "Return", "Sharpe", "MaxDD", "Trades", "Cost"]
    assert baseline.split() == ["baseline", "-11.00%", "-0.52", "-23.00%", "3", "2.40%"]
    assert buy_hold.split() == ["buy_hold", "31.00%", "1.47", "-8.00%", "1", "0.80%"]


def test_the_accuracy_lines_carry_model_naive_and_persistence_in_that_order():
    model, naive, persistence, footer = _after(
        _lines(), "--- Prediction accuracy (held-out test) ---", 4)

    assert model == "  Model        hit-rate: 91.0%   balanced-acc: 82.0%   log-loss: 0.312"
    assert naive == "  Naive(major) hit-rate: 73.0%   balanced-acc: 54.0%   log-loss: 0.946"
    assert persistence == ("  Persistence  hit-rate: 67.0%   balanced-acc: 58.0%   "
                           "(tomorrow = today)")
    # the TRAIN selection score, not the test balanced accuracy printed above it
    assert footer == "  (n=40, train best balanced-acc=85.0%)"
