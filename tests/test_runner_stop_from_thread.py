"""request_stop may be called from another thread (app/services/runner.py).

`POST /runs/{id}/stop` is a sync route, so FastAPI runs it in a worker thread,
and request_stop called `task.cancel()` from there. asyncio.Task.cancel is not
thread-safe: with the loop in debug mode it raises "Non-thread-safe operation
invoked on an event loop other than the current one" (a 500 from the route),
and without debug nothing wakes an idle loop, so the cancel only took effect
when something else did. request_stop now hands the cancel to the task's loop.

Offline: in-memory StaticPool database behind get_session_factory, an empty
benchmark fetch, a provider that returns no quote and poll_interval_seconds=30,
so the loop is parked in its sleep when the stop arrives.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.services import runner

RUN_ID = 1


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


class _EmptyProvider:
    """poll returns no quote at all, so the loop goes to its 30 s sleep."""

    def __init__(self) -> None:
        self.polled = asyncio.Event()

    async def poll(self, watchlist):
        self.polled.set()
        return []


async def test_request_stop_from_a_worker_thread_stops_a_sleeping_run(factory, monkeypatch):
    provider = _EmptyProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)
    loop = asyncio.get_running_loop()
    loop.set_debug(True)                                    # makes a cross-thread loop call raise
    try:
        task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=30))
        await asyncio.wait_for(provider.polled.wait(), 2.0)
        await asyncio.sleep(0.05)                           # let the pass reach its sleep
        assert not task.done()

        await asyncio.to_thread(runner.request_stop, RUN_ID)    # as the sync stop route does

        await asyncio.wait_for(task, 2.0)
    finally:
        loop.set_debug(False)
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}
