"""run_loop holds no pooled connection through the sleep after a booked poll
(app/services/runner.py).

The early releases are pinned elsewhere: before provider.poll, on the
unquoted-poll sleep, before the benchmark refetch and before the agent await.
The normal path is quote, decision, apply_trade, `db.refresh(run)` and then
`await asyncio.sleep(poll interval)`, which is where a healthy run spends
nearly all its time. Only the `finally: db.close()` hands the connection back
there, and nothing checked it: with enough runs asleep on a held connection
the pool is empty and the next checkout blocks the event loop.

Offline: a file-backed SQLite database in tmp_path (so the engine uses a real
QueuePool), an empty benchmark fetch, a stubbed regime_feature and clock, and
a fake provider with one BTC-USD quote. No timing is asserted: the sleep
itself records the pool and wakes the test.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
BULL = RegimeFeature(state="bull", p_next={"bull": 1.0, "sideways": 0.0, "bear": 0.0})


class _QuotedProvider:
    def __init__(self) -> None:
        self.polls = 0

    async def poll(self, watchlist):
        self.polls += 1
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                   timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]


@pytest.fixture
def provider():
    return _QuotedProvider()


@pytest.fixture
def engine(tmp_path, monkeypatch, provider):
    engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}",
                           connect_args={"check_same_thread": False})
    assert isinstance(engine.pool, QueuePool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, strategy="baseline", status="running",
                   watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: BULL)
    monkeypatch.setattr(runner, "_utc_today", lambda: date(2026, 1, 5))
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    yield engine
    engine.dispose()


async def test_no_connection_is_held_through_the_sleep_after_a_booked_poll(
        engine, provider, monkeypatch):
    real_sleep = asyncio.sleep
    held: list[int] = []
    asleep = asyncio.Event()

    async def recording_sleep(delay, *args, **kwargs):
        held.append(engine.pool.checkedout())
        asleep.set()
        await real_sleep(delay, *args, **kwargs)

    monkeypatch.setattr(runner.asyncio, "sleep", recording_sleep)

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=30))
    try:
        await asyncio.wait_for(asleep.wait(), 5.0)
    finally:
        runner.request_stop(RUN_ID)
        await asyncio.wait_for(task, 5.0)

    assert held == [0]
    assert provider.polls == 1
    with sessionmaker(bind=engine)() as db:
        assert db.query(Snapshot).count() == 1
        # the poll was booked, so apply_trade and db.refresh(run) had a connection out
        assert [t.enforced_action for t in db.query(Trade).all()] == ["BUY"]
        assert db.get(Run, RUN_ID).status == "stopped"
