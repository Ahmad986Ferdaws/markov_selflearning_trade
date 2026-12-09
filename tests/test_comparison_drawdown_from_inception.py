"""The comparison replay measures max drawdown from the starting cash, not the first fill.

_simulate_strategy's equity series starts AFTER the first snapshot's trade, so
a fee paid on day one used to vanish from max_drawdown while the returns list
(which starts from the starting cash) did count it. regime.py and evaluation.py
already treat capital at inception as a peak; the replay now does too.
Snapshot rows and the regime lookup are built by hand; no database is used.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.config import Settings
from app.models.entities import Snapshot
from app.services.comparison import _simulate_strategy
from app.services.regime import RegimeFeature

DAY_ONE = datetime(2024, 1, 2, 12, 0, tzinfo=timezone.utc)
DAY_TWO = datetime(2024, 1, 3, 12, 0, tzinfo=timezone.utc)


def _snapshots() -> list[Snapshot]:
    return [
        Snapshot(run_id=1, symbol="BTC-USD", price=100.0, volume=1.0, source="test",
                 payload_json="{}", created_at=DAY_ONE),
        Snapshot(run_id=1, symbol="BTC-USD", price=200.0, volume=1.0, source="test",
                 payload_json="{}", created_at=DAY_TWO),
    ]


def _lookup(state: str) -> dict:
    p_next = {"bull": 0.0, "bear": 0.0, "sideways": 0.0}
    p_next[state] = 1.0
    feature = RegimeFeature(state=state, p_next=p_next)
    return {DAY_ONE.date(): feature, DAY_TWO.date(): feature}


def _settings() -> Settings:
    return Settings(_env_file=None, fee_pct=0.3, slippage_pct=0.5)


def test_the_fee_paid_on_the_first_snapshot_counts_as_drawdown_from_the_starting_cash():
    metrics = _simulate_strategy("baseline", _snapshots(), _settings(), False,
                                 _lookup("bull"), starting_cash=1000.0)

    # the 15% baseline BUY of 150 pays 150 * 0.008 / 1.008 in costs on day one;
    # the price then doubles, so that day-one loss is the whole drawdown
    assert metrics.max_drawdown == pytest.approx(-(150 * 0.008 / 1.008) / 1000)
    assert metrics.max_drawdown < 0.0


def test_a_replay_that_never_trades_has_no_drawdown():
    metrics = _simulate_strategy("baseline", _snapshots(), _settings(), False,
                                 _lookup("sideways"), starting_cash=1000.0)

    assert metrics.num_trades == 0
    assert metrics.max_drawdown == 0.0
