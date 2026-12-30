"""A bare task cancel during the first benchmark download stops the run unpolled
(app/services/runner.py run_loop).

run_loop swallows a CancelledError raised by the benchmark download so that it
can still finalise the run, and sets the run's stop flag there so the polling
loop is skipped. The neighbouring test (tests/test_runner_benchmark_fetch_failure.py)
cancels through request_stop, which has already set that flag itself, so the
assignment in run_loop could be removed without any test noticing. A cancel
that does not come from request_stop (asyncio.run teardown, a server
cancelling its tasks) would then be swallowed and the run would start polling
with nobody left to stop it.

Offline: the session factory is an in-memory StaticPool database, the fetch is
a fake that sleeps on its worker thread, the provider is a counting fake, and
poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import threading
import time

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import runner

RUN_ID = 1


@pytest.fixture
def factory(monkeypatch):
    """Fresh registries and an in-memory DB behind get_session_factory holding
    one running run."""
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


class _Provider:
    """Counts polls. A loop that wrongly starts asks for its own stop, so the
    test ends instead of polling forever."""

    def __init__(self) -> None:
        self.polls = 0

    async def poll(self, watchlist, **_kwargs):
        self.polls += 1
        runner.request_stop(RUN_ID)
        return []


async def test_a_bare_cancel_during_the_benchmark_fetch_finalises_without_polling(
        factory, monkeypatch):
    fetch_started = threading.Event()

    def slow_fetch(*args, **kwargs):
        fetch_started.set()
        time.sleep(0.2)
        return pd.DataFrame()

    provider = _Provider()
    monkeypatch.setattr(runner, "fetch_daily_history", slow_fetch)
    monkeypatch.setattr(runner, "get_provider", lambda *args, **kwargs: provider)

    task = runner.start_run_task(
        RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    # the cancel has to land on the in-flight download, so yield until the
    # worker thread is inside it
    for _ in range(200):
        if fetch_started.is_set():
            break
        await asyncio.sleep(0.005)
    assert fetch_started.is_set()
    # NOT request_stop: nothing has set the run's stop flag
    assert not runner._stop_flags.get(RUN_ID, False)
    task.cancel()

    await asyncio.wait_for(task, 2.0)

    assert not task.cancelled()         # the loop swallowed the cancel and finalised
    assert provider.polls == 0
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
        assert db.query(Snapshot).count() == 0
