"""An orderly shutdown of the web app finalises the runs still polling
(app/services/runner.py stop_all_runs, called from app/main.py's lifespan).

The lifespan had nothing after its `yield`. On SIGTERM (what `kill`, docker
stop and service managers send) uvicorn runs the lifespan shutdown and then
re-raises the signal before asyncio can cancel the run tasks, so their rows
stayed "running" in the database of a server that had been stopped cleanly.

Offline: in-memory StaticPool database behind get_session_factory, an empty
benchmark fetch, a provider that returns no quote, poll_interval_seconds=30
(each loop is parked in its sleep when the stop arrives) and init_db patched
out so no database file is created.
"""

from __future__ import annotations

import asyncio

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.main as main
from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.services import runner

RUN_IDS = (1, 2)


class _EmptyProvider:
    """poll returns no quote at all and records which watchlists it was asked for."""

    def __init__(self) -> None:
        self.polled: list[str] = []
        self.all_polled = asyncio.Event()

    async def poll(self, watchlist):
        self.polled.extend(watchlist)
        if len(self.polled) >= len(RUN_IDS):
            self.all_polled.set()
        return []


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        for run_id in RUN_IDS:
            db.add(Run(id=run_id, status="running", watchlist=f"SYM{run_id}", trade_symbol=f"SYM{run_id}"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


@pytest.fixture
def provider(monkeypatch):
    provider = _EmptyProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)
    return provider


def _settings() -> Settings:
    return Settings(_env_file=None, poll_interval_seconds=30)


def _statuses(factory) -> dict[int, str]:
    with factory() as db:
        return {run_id: db.get(Run, run_id).status for run_id in RUN_IDS}


async def test_stop_all_runs_finalises_every_active_run(factory, provider):
    tasks = [runner.start_run_task(run_id, _settings()) for run_id in RUN_IDS]
    await asyncio.wait_for(provider.all_polled.wait(), 2.0)
    assert _statuses(factory) == {1: "running", 2: "running"}

    await asyncio.wait_for(runner.stop_all_runs(), 2.0)

    assert all(task.done() for task in tasks)               # awaited, not just cancelled
    assert _statuses(factory) == {1: "stopped", 2: "stopped"}
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}


async def test_stop_all_runs_returns_when_nothing_is_running(factory):
    await asyncio.wait_for(runner.stop_all_runs(), 2.0)

    assert _statuses(factory) == {1: "running", 2: "running"}   # rows without a task are not touched
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}


async def test_leaving_the_lifespan_stops_a_run_started_inside_it(factory, provider, monkeypatch):
    created: list[bool] = []
    monkeypatch.setattr(main, "init_db", lambda: created.append(True))

    async with main.lifespan(main.app):
        tasks = [runner.start_run_task(run_id, _settings()) for run_id in RUN_IDS]
        await asyncio.wait_for(provider.all_polled.wait(), 2.0)
        assert _statuses(factory) == {1: "running", 2: "running"}

    assert created == [True]                                # startup still ran, on the patched init_db
    assert all(task.done() for task in tasks)
    assert _statuses(factory) == {1: "stopped", 2: "stopped"}
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}
