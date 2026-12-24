"""format_daily_report's policy rows are as wide as their header, field for field.

The trading table of app/services/evaluation.py padded its header to
10/8/8/7/8 characters for Return/Sharpe/MaxDD/Trades/Cost but its rows to
9/8/7/7/7, so every row ended three characters short and Return, MaxDD and
Cost sat left of their headings. tests/test_daily_report_columns.py compares
.split() output only, which passes either way. Here the end column of every
numeric field is compared with the end column of its heading.
"""

from __future__ import annotations

import re

import pytest

from app.services.evaluation import (
    AccuracyMetrics,
    DailyReport,
    PolicyResult,
    format_daily_report,
)

TRADING_HEADER = "--- Trading (test, net of costs) ---"


def _report(policies: list[PolicyResult]) -> DailyReport:
    return DailyReport(
        symbol="SYN", chosen_window=20, chosen_k=0.5, train_size=100, test_size=40,
        regime_mix={"sideways": 0.6, "bull": 0.4},
        accuracy=AccuracyMetrics(
            hit_rate=0.91, balanced_accuracy=0.82, log_loss=0.312,
            naive_hit_rate=0.73, naive_balanced=0.54, naive_log_loss=0.946,
            persistence_hit_rate=0.67, persistence_balanced=0.58,
            n=40, n_switch=4, switch_recall=0.25, switch_attempts=6),
        policies=policies,
        train_best_score=0.85, data_hash="abcdef0123456789", warnings=[],
    )


def _table(policies: list[PolicyResult]) -> tuple[str, list[str]]:
    lines = format_daily_report(_report(policies)).splitlines()
    start = lines.index(TRADING_HEADER) + 1
    return lines[start], lines[start + 1:start + 1 + len(policies)]


def _numeric_field_ends(line: str) -> list[int]:
    return [m.end() for m in re.finditer(r"\S+", line)][1:]


REPORTS = {
    "the two policies of test_daily_report_columns": [
        PolicyResult("baseline", -0.11, -0.52, -0.23, 3, 0.024),
        PolicyResult("buy_hold", 0.31, 1.47, -0.08, 1, 0.008),
    ],
    "a 12-character name and a total loss": [
        PolicyResult("twelve_chars", -1.0, -3.21, -1.0, 137, 0.1234),
        PolicyResult("buy_hold", 0.31, 1.47, -0.08, 1, 0.008),
    ],
}


@pytest.mark.parametrize("policies", list(REPORTS.values()), ids=list(REPORTS))
def test_every_policy_row_is_as_long_as_the_header(policies):
    header, rows = _table(policies)

    assert len(rows) == len(policies)
    assert [len(row) for row in rows] == [len(header)] * len(rows)


@pytest.mark.parametrize("policies", list(REPORTS.values()), ids=list(REPORTS))
def test_each_numeric_field_ends_under_the_end_of_its_heading(policies):
    header, rows = _table(policies)

    heading_ends = _numeric_field_ends(header)
    assert len(heading_ends) == 5
    for row in rows:
        assert _numeric_field_ends(row) == heading_ends


def test_the_total_loss_row_prints_its_figures_unchanged():
    _, rows = _table(REPORTS["a 12-character name and a total loss"])

    assert rows[0].split() == ["twelve_chars", "-100.00%", "-3.21", "-100.00%", "137", "12.34%"]
