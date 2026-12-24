"""A close exactly at its basis is not a win in the legacy comparison replay.

app/services/comparison.py:_simulate_strategy counts a win only when the
proceeds of a SELL are strictly above the basis of what was sold. FEE_PCT=0
and SLIPPAGE_PCT=0 are valid settings, and then a flat-price round trip closes
exactly at its basis. Loosening the comparison to `>=` would report a 100% win
rate for a strategy that made nothing, and no test noticed: the other replay
tests all use costs or a price move.

Offline: two unsaved snapshots and a plain dict for the regime lookup. The
inputs are exact in binary floating point (15% of 1000.0 at 100.0 buys 1.5
units; half of that is 0.75), so the equalities below are exact.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from app.config import Settings
from app.models.entities import Snapshot
from app.services.comparison import (
    ComparisonReport,
    StrategyMetrics,
    _simulate_strategy,
    format_report,
)
from app.services.regime import RegimeFeature

BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})
BEAR = RegimeFeature(state="bear", p_next={"bull": 0.05, "bear": 0.9, "sideways": 0.05})
LOOKUP = {date(2024, 1, 1): BULL, date(2024, 1, 2): BEAR}


def _round_trip(second_price: float, **costs: float) -> StrategyMetrics:
    """BUY 15% at 100.0 on the bull day, SELL 50% of it on the bear day."""
    snaps = [
        Snapshot(symbol="X", price=price, volume=1.0, source="test", payload_json=None,
                 created_at=datetime(2024, 1, day, tzinfo=UTC))
        for day, price in enumerate((100.0, second_price), start=1)
    ]
    settings = Settings(_env_file=None, **costs)
    return _simulate_strategy("baseline", snaps, settings, False, LOOKUP, starting_cash=1000.0)


def test_a_flat_price_close_at_zero_cost_is_a_close_but_not_a_win():
    m = _round_trip(100.0, fee_pct=0, slippage_pct=0)

    assert m.num_trades == 2
    assert m.num_closes == 1
    assert m.win_rate == 0.0
    assert m.total_return == 0.0
    assert m.total_costs == 0.0


def test_the_same_close_one_dollar_higher_is_a_win():
    m = _round_trip(101.0, fee_pct=0, slippage_pct=0)

    assert m.num_closes == 1
    assert m.win_rate == 1.0


def test_a_flat_price_close_at_the_default_costs_is_a_loss():
    m = _round_trip(100.0)

    assert m.num_closes == 1
    assert m.win_rate == 0.0
    assert m.total_costs > 0


def test_the_report_prints_zero_percent_not_na_for_the_break_even_close():
    baseline = _round_trip(100.0, fee_pct=0, slippage_pct=0)
    agent = StrategyMetrics(name="agent", total_return=0.0, annual_sharpe=0.0, max_drawdown=0.0,
                            win_rate=0.0, num_trades=0, total_costs=0.0, guard_interventions=0)
    report = ComparisonReport(baseline=baseline, agent=agent, headline_agent_minus_baseline=0.0,
                              snapshot_count=2, sharpe_periods_per_year=365.0)

    [row] = [line for line in format_report(report).splitlines()
             if line.startswith("Win rate (per close)")]

    # a close happened, so the baseline column is a real 0.00%; the agent never closed
    assert row.split() == ["Win", "rate", "(per", "close)", "0.00%", "n/a"]
