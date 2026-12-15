"""run_loop holds no pooled connection while it awaits a poll or sleeps
(app/services/runner.py).

The loop read the Run row, which checks a connection out, and then awaited
`provider.poll` with it; a poll without a quote for the trade symbol also slept
the whole poll interval inside the same try, before the session was closed.
With enough runs the pool was empty, and because the next checkout blocks on
the event loop, the whole server froze until pool_timeout.

Offline: a file-backed SQLite database in tmp_path (so the engine uses a real
QueuePool, not the StaticPool of the other runner tests), an empty benchmark
fetch and fake providers.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.services import runner

RUN_ID = 1


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}",
                           connect_args={"check_same_thread": False})
    assert isinstance(engine.pool, QueuePool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    yield engine
    engine.dispose()


class _ParkedProvider:
    """poll signals that it was called, then awaits an Event nobody sets."""

    def __init__(self) -> None:
        self.polled = asyncio.Event()

    async def poll(self, watchlist):
        self.polled.set()
        await asyncio.Event().wait()


class _EmptyProvider:
    """poll returns no quote at all, so the loop skips to its sleep."""

    def __init__(self) -> None:
        self.polled = asyncio.Event()

    async def poll(self, watchlist):
        self.polled.set()
        return []


async def _checked_out_after_the_poll_then_stop(engine, monkeypatch, provider) -> int:
    """Run the loop until it is parked after the poll call, count the
    connections it holds there, then stop it and check it was finalised."""
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)
    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=30))
    try:
        await asyncio.wait_for(provider.polled.wait(), 2.0)
        await asyncio.sleep(0.05)                           # let the pass reach its await
        assert not task.done()
        held = engine.pool.checkedout()
    finally:
        runner.request_stop(RUN_ID)
        await asyncio.wait_for(task, 2.0)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("select status from runs").scalar() == "stopped"
    return held


async def test_no_connection_is_held_while_the_provider_poll_is_awaited(engine, monkeypatch):
    assert await _checked_out_after_the_poll_then_stop(engine, monkeypatch, _ParkedProvider()) == 0


async def test_no_connection_is_held_while_an_unquoted_poll_sleeps(engine, monkeypatch):
    assert await _checked_out_after_the_poll_then_stop(engine, monkeypatch, _EmptyProvider()) == 0
