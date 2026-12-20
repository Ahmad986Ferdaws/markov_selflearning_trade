"""format_report prints the win rate as n/a for a strategy that closed no trade.

_simulate_strategy (app/services/comparison.py) sets win_rate = 0.0 when there
were no closes, and the text report printed it as "0.00%" directly above
"Closes 0": a strategy that never sold read as one that lost every close.
With the default fail-closed settings the agent leg never trades, so its
column always showed a 0% win rate. Only the text changes: StrategyMetrics
and the HTTP response keep the float 0.0.
"""

from __future__ import annotations

from dataclasses import asdict

from app.services.comparison import ComparisonReport, StrategyMetrics, format_report


def _metrics(name: str, *, win_rate: float, num_closes: int) -> StrategyMetrics:
    return StrategyMetrics(name=name, total_return=0.01, annual_sharpe=0.5, max_drawdown=-0.02,
                           win_rate=win_rate, num_trades=max(1, num_closes), total_costs=1.0,
                           guard_interventions=0, num_closes=num_closes, regimes_seen=2)


def _report(baseline: StrategyMetrics, agent: StrategyMetrics) -> ComparisonReport:
    return ComparisonReport(baseline=baseline, agent=agent,
                            headline_agent_minus_baseline=agent.total_return - baseline.total_return,
                            snapshot_count=5, sharpe_periods_per_year=525_600.0)


def _win_rate_row(report: ComparisonReport) -> str:
    [row] = [line for line in format_report(report).splitlines()
             if line.startswith("Win rate (per close)")]
    return row


def test_a_strategy_with_no_close_prints_na_beside_a_real_win_rate():
    baseline = _metrics("baseline", win_rate=0.0, num_closes=0)
    report = _report(baseline, _metrics("agent", win_rate=0.5, num_closes=2))

    row = _win_rate_row(report)

    assert row.split() == ["Win", "rate", "(per", "close)", "n/a", "50.00%"]
    assert "0.00%" not in row.replace("50.00%", "")
    # the number itself is untouched: only the text report says n/a
    assert baseline.win_rate == 0.0
    assert asdict(report)["baseline"]["win_rate"] == 0.0


def test_na_is_right_aligned_in_the_same_column_as_a_percentage():
    with_close = _win_rate_row(_report(_metrics("baseline", win_rate=0.25, num_closes=4),
                                       _metrics("agent", win_rate=0.5, num_closes=2)))
    without_close = _win_rate_row(_report(_metrics("baseline", win_rate=0.0, num_closes=0),
                                          _metrics("agent", win_rate=0.0, num_closes=0)))

    assert len(without_close) == len(with_close)
    assert without_close.split() == ["Win", "rate", "(per", "close)", "n/a", "n/a"]
    assert without_close.index("n/a") + len("n/a") == with_close.index("25.00%") + len("25.00%")
    assert without_close.endswith("n/a") and with_close.endswith("50.00%")


def test_closes_that_all_lost_still_print_zero_percent():
    row = _win_rate_row(_report(_metrics("baseline", win_rate=0.0, num_closes=2),
                                _metrics("agent", win_rate=0.0, num_closes=2)))

    assert row.split() == ["Win", "rate", "(per", "close)", "0.00%", "0.00%"]
    assert "n/a" not in row
