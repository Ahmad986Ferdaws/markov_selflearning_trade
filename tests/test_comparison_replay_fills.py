"""Pin the legacy comparison replay's fills, including its SELL branch.

app/services/comparison.py:_simulate_strategy re-implements the fill math for
the legacy /runs comparison. No other test drove a SELL through it, so the
proceeds, realized-PnL, win count and the guard-intervention counter could be
broken without a test failing. This replays six hand-built snapshots through
the baseline leg and checks every metric against values worked out by hand.

Offline: the snapshots are unsaved rows and the regime lookup is a plain dict.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from app.config import Settings
from app.models.entities import Snapshot
from app.services.comparison import _simulate_strategy
from app.services.regime import RegimeFeature

PRICES = [100.0, 100.0, 110.0, 120.0, 90.0, 95.0]
BULL = RegimeFeature(state="bull", p_next={"bull": 0.5, "bear": 0.2, "sideways": 0.3})
BEAR = RegimeFeature(state="bear", p_next={"bull": 0.2, "bear": 0.5, "sideways": 0.3})
SIDEWAYS = RegimeFeature(state="sideways", p_next={"bull": 0.3, "bear": 0.2, "sideways": 0.5})
STATES = [BEAR, BULL, BULL, BEAR, BEAR, SIDEWAYS]


def _replay():
    snaps = [
        Snapshot(symbol="BTC-USD", price=price, volume=1.0, source="test", payload_json=None,
                 created_at=datetime(2024, 1, day, tzinfo=UTC))
        for day, price in enumerate(PRICES, start=1)
    ]
    lookup = {date(2024, 1, day): feat for day, feat in enumerate(STATES, start=1)}
    settings = Settings(_env_file=None, fee_pct=0.3, slippage_pct=0.5, max_allocation_pct=20,
                        poll_interval_seconds=86400)
    return _simulate_strategy("baseline", snaps, settings, False, lookup, starting_cash=1000.0)


def test_baseline_replay_counts_fills_closes_wins_and_the_rejected_opening_sell():
    m = _replay()

    # day 0: bear -> SELL 50% with no position, rejected by the guard
    assert m.guard_interventions == 1
    # BUY, BUY, SELL (win), SELL (loss); the sideways day holds
    assert m.num_trades == 4
    assert m.num_closes == 2
    assert m.win_rate == 0.5
    assert m.regimes_seen == 3


def test_baseline_replay_costs_are_the_sum_of_the_four_per_fill_fees():
    fee_rate = (0.3 + 0.5) / 100            # 0.008
    qty1 = 150 / 100.8                      # 15% of 1000 at exec 100 * 1.008
    qty2 = 127.5 / 110.88                   # 15% of 850 at exec 110 * 1.008
    held = qty1 + qty2
    expected_costs = (
        (150 - 150 / 100.8 * 100)           # BUY at 100
        + (127.5 - 127.5 / 110.88 * 110)    # BUY at 110
        + held * 0.5 * 120 * fee_rate       # SELL 50% at 120 (exec 119.04)
        + held * 0.25 * 90 * fee_rate       # SELL 50% of the rest at 90 (exec 89.28)
    )

    m = _replay()

    assert expected_costs == pytest.approx(3.943452380952394)
    assert m.total_costs == pytest.approx(expected_costs)


def test_baseline_replay_return_sharpe_and_drawdown():
    m = _replay()

    assert m.total_return == pytest.approx(0.0010450487012987342)
    assert m.annual_sharpe == pytest.approx(0.3279405824176898)
    assert m.max_drawdown == pytest.approx(-0.03858637842572898)
