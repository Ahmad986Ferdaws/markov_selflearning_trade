"""One full legacy runner poll: every snapshot persisted, only the trade symbol traded.

The other runner tests stop before a poll trades (or assert Trade count == 0),
so nothing drove run_loop (app/services/runner.py) through the path that
persists the whole watchlist, picks the trade symbol's price, and books the
baseline intent on the paper ledger. This pins that path end to end for one
poll: ETH-USD and BTC-USD snapshots are both persisted at their own prices,
the only Trade is a BTC-USD BUY at the fee- and slippage-adjusted 100.8, and
15% of 1000 leaves cash at 850.

Offline: in-memory StaticPool database, empty benchmark history, a bull regime
stub, a fake provider that parks inside its second poll (so exactly one poll
trades), and poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import UTC, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", strategy="baseline", cash=1000.0,
                   watchlist="ETH-USD,BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    # a bull regime makes baseline_decision BUY 15%
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: RegimeFeature(
        state="bull", p_next={"bull": 0.6, "bear": 0.2, "sideways": 0.2}))
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


class _OnePollProvider:
    """First poll returns both quotes; the second parks until cancelled."""

    def __init__(self) -> None:
        self.polls: list[list[str]] = []
        self.second_poll = asyncio.Event()
        self._never = asyncio.Event()

    async def poll(self, watchlist):
        self.polls.append(list(watchlist))
        if len(self.polls) > 1:
            self.second_poll.set()
            await self._never.wait()
        now = datetime(2026, 1, 1, tzinfo=UTC)
        return [
            NormalizedSnapshot(symbol="ETH-USD", price=10.0, volume=1.0, timestamp=now),
            NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=2.0, timestamp=now),
        ]


async def test_one_poll_persists_every_snapshot_and_trades_only_the_trade_symbol(factory, monkeypatch):
    provider = _OnePollProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    try:
        await asyncio.wait_for(provider.second_poll.wait(), 2.0)
    except TimeoutError:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        pytest.fail("the loop never came back for a second poll")

    with factory() as db:
        first = db.query(Trade).order_by(Trade.id).first()
    assert first is not None, "the first poll booked no trade"

    runner.request_stop(RUN_ID)
    await asyncio.wait_for(task, 2.0)

    assert provider.polls[0] == ["ETH-USD", "BTC-USD"]
    assert (first.symbol, first.intent_action, first.enforced_action) == ("BTC-USD", "BUY", "BUY")
    assert first.enforced_percentage == pytest.approx(15.0)
    assert first.execution_price == pytest.approx(100.0 * (1 + 0.003 + 0.005))
    assert first.execution_price == pytest.approx(100.8)
    with factory() as db:
        snaps = {(s.symbol, s.price) for s in db.query(Snapshot).filter_by(run_id=RUN_ID)}
        assert snaps == {("ETH-USD", 10.0), ("BTC-USD", 100.0)}
        assert {t.symbol for t in db.query(Trade).filter_by(run_id=RUN_ID)} == {"BTC-USD"}
        run = db.get(Run, RUN_ID)
        assert run.cash == pytest.approx(850.0)
        assert run.status == "stopped"
    assert RUN_ID not in runner._active_tasks
    assert RUN_ID not in runner._stop_flags
