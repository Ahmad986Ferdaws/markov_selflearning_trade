"""run_loop clears its registries even when the finalising write fails
(app/services/runner.py).

After the loop, run_loop opens a session, marks the row stopped and commits,
and only then popped _active_tasks and _stop_flags. SQLite allows one writer,
and the loop and the sync routes both write: when that last write hit
"database is locked" the task ended with the exception (which nobody awaits)
and both registries kept the finished task for the life of the process.

Offline: in-memory StaticPool database, an empty benchmark fetch, a provider
whose poll raises NotImplementedError (so the loop ends after one pass), and a
session factory that fails on the finalising session only.
"""

from __future__ import annotations

import asyncio
import logging

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.services import runner

RUN_ID = 2


class _StubProvider:
    async def poll(self, watchlist):
        raise NotImplementedError("stub provider")


class _CommitFails:
    """Wraps a real session; the finalising commit raises 'database is locked'."""

    def __init__(self, session) -> None:
        self._session = session
        self.closed = False

    def get(self, *args, **kwargs):
        return self._session.get(*args, **kwargs)

    def commit(self) -> None:
        raise OperationalError("UPDATE runs SET status=?", {}, Exception("database is locked"))

    def close(self) -> None:
        self.closed = True
        self._session.close()


@pytest.fixture
def session_factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "get_provider", lambda name: _StubProvider())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


def _finalise_errors(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "could not mark" in r.getMessage()]


async def test_a_finalising_session_that_cannot_be_opened_still_clears_the_registries(
        session_factory, monkeypatch, caplog):
    sessions: list[object] = []

    def factory():
        if sessions:                                        # the loop's session was the first
            raise OperationalError("BEGIN", {}, Exception("database is locked"))
        sessions.append(session_factory())
        return sessions[0]

    monkeypatch.setattr(runner, "get_session_factory", lambda: factory)
    caplog.set_level(logging.ERROR, logger="app.services.runner")

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    await asyncio.wait_for(task, 2.0)

    assert task.exception() is None                         # not "Task exception was never retrieved"
    records = _finalise_errors(caplog)
    assert len(records) == 1
    assert records[0].levelno == logging.ERROR
    assert records[0].getMessage() == f"run_loop could not mark run_id={RUN_ID} stopped"
    assert "database is locked" in caplog.text              # the traceback is logged with it
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}


async def test_a_finalising_commit_that_fails_still_closes_the_session_and_clears_the_registries(
        session_factory, monkeypatch, caplog):
    sessions: list[object] = []

    def factory():
        session = session_factory()
        sessions.append(session if not sessions else _CommitFails(session))
        return sessions[-1]

    monkeypatch.setattr(runner, "get_session_factory", lambda: factory)
    caplog.set_level(logging.ERROR, logger="app.services.runner")

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    await asyncio.wait_for(task, 2.0)

    assert task.exception() is None
    assert len(_finalise_errors(caplog)) == 1
    assert len(sessions) == 2 and sessions[1].closed        # the inner finally still ran
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}


async def test_a_finalising_write_that_succeeds_logs_nothing_about_it(session_factory, monkeypatch, caplog):
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    caplog.set_level(logging.ERROR, logger="app.services.runner")

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    await asyncio.wait_for(task, 2.0)

    assert _finalise_errors(caplog) == []
    with session_factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
    assert runner._active_tasks == {}
    assert runner._stop_flags == {}
