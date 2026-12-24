"""run_loop holds no pooled connection while it refetches the benchmark
history on a UTC day change (app/services/runner.py).

The loop hands its connection back before it awaits a poll, but the day-change
refetch comes after persist_snapshot and `run.trade_symbol` have checked one
out again, so the download ran with it held: enough runs crossing midnight
together could drain the pool and freeze the event loop.

Offline: a file-backed SQLite database in tmp_path (so the engine uses a real
QueuePool), a patched _utc_today, a stubbed regime_feature, a fake provider
and a fetch that records how many connections are checked out when it runs.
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
from app.models.entities import Run
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
DAY_1 = date(2026, 1, 5)
DAY_2 = date(2026, 1, 6)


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
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    yield engine
    engine.dispose()


async def test_no_connection_is_held_while_the_day_change_refetch_runs(engine, monkeypatch):
    clock = {"today": DAY_1}
    monkeypatch.setattr(runner, "_utc_today", lambda: clock["today"])
    monkeypatch.setattr(
        runner, "regime_feature",
        lambda history, **kwargs: RegimeFeature(
            state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0}))

    class _Provider:
        async def poll(self, watchlist):
            clock["today"] = DAY_2                          # the day changes at the first poll
            runner._stop_flags[RUN_ID] = True               # this poll still completes
            return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                       timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]

    monkeypatch.setattr(runner, "get_provider", lambda name: _Provider())

    held_during_fetch: list[int] = []

    def fetch(*args, **kwargs):
        held_during_fetch.append(engine.pool.checkedout())
        return pd.DataFrame()

    monkeypatch.setattr(runner, "fetch_daily_history", fetch)

    settings = Settings(_env_file=None, poll_interval_seconds=0)
    await asyncio.wait_for(runner.run_loop(RUN_ID, settings), 2.0)

    assert held_during_fetch == [0, 0]                      # the start fetch, then the refresh
    with engine.connect() as conn:
        assert conn.exec_driver_sql("select status from runs").scalar() == "stopped"
