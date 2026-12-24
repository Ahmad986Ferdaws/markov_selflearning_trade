"""format_report keeps every table row under its header (app/services/comparison.py).

The header and the Sharpe, Trades, Closes, Total costs and Guard rows padded
both value columns to 12 characters, while the Total return, Max drawdown and
Win rate rows padded them to 11. Those three rows were 50 characters wide
under a 52-character header, so the Baseline figure sat one column to the
left of its heading and the Agent figure two. Text only: no number changes.
"""

from __future__ import annotations

from app.services.comparison import ComparisonReport, StrategyMetrics, format_report

ROW_LABELS = ("Metric", "Total return", "Sharpe (ann@2,102,400/yr)", "Max drawdown",
              "Win rate (per close)", "Trades", "Closes", "Total costs", "Guard interventions")


def _metrics(name: str, *, total_return: float, num_closes: int) -> StrategyMetrics:
    return StrategyMetrics(name=name, total_return=total_return, annual_sharpe=-1.234,
                           max_drawdown=-0.125, win_rate=0.5 if num_closes else 0.0,
                           num_trades=num_closes + 1, total_costs=3.94, guard_interventions=1,
                           num_closes=num_closes, regimes_seen=2)


def _table(num_closes: int) -> list[str]:
    report = ComparisonReport(
        baseline=_metrics("baseline", total_return=-0.10, num_closes=num_closes),
        agent=_metrics("agent", total_return=0.05, num_closes=num_closes),
        headline_agent_minus_baseline=0.15, snapshot_count=5,
        sharpe_periods_per_year=2_102_400.0)
    lines = format_report(report).splitlines()
    table = lines[lines.index(next(line for line in lines if line.startswith("Metric"))):][:9]
    assert [row[:26].rstrip() for row in table] == list(ROW_LABELS)
    return table


def _assert_rows_sit_under_the_header(table: list[str]) -> None:
    header = table[0]
    baseline_end = header.index("Baseline") + len("Baseline")
    agent_end = header.index("Agent") + len("Agent")
    assert (baseline_end, agent_end, len(header)) == (39, 52, 52)
    for row in table:
        assert len(row) == len(header), row
        # each value is right-aligned: its last character is under the heading's
        assert row[baseline_end - 1] != " " and row[baseline_end] == " ", row
        assert row[agent_end - 1] != " ", row
        assert len(row.split()) == len(row[:26].split()) + 2, row


def test_every_row_is_as_wide_as_the_header_and_ends_under_its_headings():
    table = _table(num_closes=2)

    _assert_rows_sit_under_the_header(table)
    assert table[1].split()[-2:] == ["-10.00%", "5.00%"]
    assert table[1][:39].endswith(" -10.00%") and table[1].endswith(" 5.00%")
    assert table[3].split()[-2:] == ["-12.50%", "-12.50%"]
    assert table[4].split()[-2:] == ["50.00%", "50.00%"]


def test_the_na_win_rate_row_ends_under_the_same_headings():
    table = _table(num_closes=0)

    _assert_rows_sit_under_the_header(table)
    assert table[4].split()[-2:] == ["n/a", "n/a"]
    assert table[4][:39].endswith(" n/a") and table[4].endswith(" n/a")
