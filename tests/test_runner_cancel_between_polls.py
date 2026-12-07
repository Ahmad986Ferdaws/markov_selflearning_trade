"""request_stop during the sleep between polls still finalises the run.

A healthy run_loop (app/services/runner.py) spends almost all of its time in
the `asyncio.sleep(poll_interval_seconds)` between polls. That sleep sat
outside the try/except that catches CancelledError, so request_stop's cancel
escaped run_loop: the finalisation never ran, the row was never marked
stopped by the loop, and both registries kept the run forever.
tests/test_runner_request_stop_cancels.py pins the cancel landing inside
`provider.poll`; this pins it landing on the sleep.

Offline: in-memory StaticPool database behind get_session_factory, an empty
benchmark fetch, a fixed sideways regime feature, a provider that returns one
snapshot per poll, and poll_interval_seconds=30 so the loop is parked in the
sleep when the stop arrives.
"""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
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
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: RegimeFeature(
        state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0}))
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


class _OneSnapshotProvider:
    """poll returns one trade-symbol snapshot and signals that it has returned."""

    def __init__(self) -> None:
        self.polled = asyncio.Event()
        self.polls: list[list[str]] = []

    async def poll(self, watchlist):
        self.polls.append(list(watchlist))
        self.polled.set()
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                   timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]


async def test_request_stop_during_the_sleep_between_polls_finalises_the_run(factory, monkeypatch):
    provider = _OneSnapshotProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=30))
    try:
        await asyncio.wait_for(provider.polled.wait(), 2.0)
    except TimeoutError:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        pytest.fail("the loop never reached provider.poll")
    await asyncio.sleep(0.05)                               # let the pass finish and reach the sleep
    assert not task.done()
    with factory() as db:
        assert db.query(Snapshot).count() == 1              # the pass completed: parked in the sleep

    runner.request_stop(RUN_ID)

    await asyncio.wait_for(task, 2.0)                      # returns; used to raise CancelledError
    assert provider.polls == [["BTC-USD"]]                 # no second poll after the stop
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
    assert RUN_ID not in runner._active_tasks
    assert RUN_ID not in runner._stop_flags
