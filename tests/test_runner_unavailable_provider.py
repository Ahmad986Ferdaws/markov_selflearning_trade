"""A run whose ingestion provider can never poll is stopped, not retried forever.

POST /runs refuses ingestion_provider='dexscreener', but a pre-existing row was
still looped by app/services/runner.py: DexScreenerProvider.poll raises
NotImplementedError (and get_provider raises ValueError for an unknown name),
the generic `except Exception` logged a traceback and the loop retried every
poll, so the row never left 'running'. Both cases now log ONE error and break,
so the finaliser marks the row 'stopped' and pops both registries.

Offline: in-memory StaticPool database, empty benchmark history, the real
get_provider, poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import logging

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.services import runner

RUN_ID = 1


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


@pytest.mark.parametrize("provider_name", ["dexscreener", "bogus"])
async def test_a_run_whose_provider_is_unavailable_stops_after_one_error(factory, caplog, provider_name):
    with factory() as db:
        db.add(Run(id=RUN_ID, status="running", ingestion_provider=provider_name,
                   watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()

    with caplog.at_level(logging.ERROR, logger="app.services.runner"):
        task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
        await asyncio.wait_for(task, timeout=2.0)

    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert errors == [
        f"run_loop run_id={RUN_ID}: ingestion provider {provider_name!r} is unavailable; stopping run"
    ]
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
        assert db.query(Snapshot).count() == 0
        assert db.query(Trade).count() == 0
    assert RUN_ID not in runner._active_tasks
    assert RUN_ID not in runner._stop_flags
