"""The legacy comparison replay flattens a position once it has decayed to dust.

app/services/comparison.py:_simulate_strategy sets a position of at most 1e-12
units to exactly zero after a SELL, as ledger.apply_trade does. The baseline
sells 50% on every bear snapshot, so without the flatten it would keep selling
an ever smaller position: the close count, the trade count and the win-rate
denominator would then grow with the number of bear snapshots. Nothing pinned
the replay's copy of the rule (replacing the check with `qty < 0` passed the
whole suite).

One bull day buys 15% of 1000 at 100 with the default costs; every following
bear day halves the position. The 41st halving leaves at most 1e-12 units,
which is flattened, so every later SELL is a guard rejection, not a fill.

Offline: unsaved snapshots and a plain dict for the regime lookup.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.config import Settings
from app.models.entities import Snapshot
from app.services.comparison import StrategyMetrics, _simulate_strategy
from app.services.regime import RegimeFeature

START = datetime(2024, 1, 1, tzinfo=UTC)
BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})
BEAR = RegimeFeature(state="bear", p_next={"bull": 0.05, "bear": 0.9, "sideways": 0.05})


def _replay(bear_days: int) -> StrategyMetrics:
    days = [START + timedelta(days=i) for i in range(bear_days + 1)]
    snaps = [
        Snapshot(symbol="X", price=100.0, volume=1.0, source="test", payload_json=None,
                 created_at=day)
        for day in days
    ]
    lookup = {day.date(): BEAR for day in days}
    lookup[START.date()] = BULL
    return _simulate_strategy("baseline", snaps, Settings(_env_file=None), False, lookup,
                              starting_cash=1000.0)


@pytest.mark.parametrize("bear_days", [60, 200])
def test_a_halving_position_closes_after_41_sells_however_long_the_bear_run(bear_days):
    m = _replay(bear_days)

    assert m.num_closes == 41
    assert m.num_trades == 42          # the one BUY plus the 41 SELLs


def test_every_sell_after_the_flatten_is_a_guard_rejection_not_a_fill():
    short, long = _replay(60), _replay(200)

    assert (long.num_trades, long.num_closes) == (short.num_trades, short.num_closes)
    # the 140 extra bear days find no position to sell
    assert long.guard_interventions - short.guard_interventions == 140
    assert short.guard_interventions == 60 - 41
