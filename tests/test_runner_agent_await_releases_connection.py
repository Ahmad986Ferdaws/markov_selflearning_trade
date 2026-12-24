"""run_loop holds no pooled connection while it awaits the legacy agent's
reply (app/services/runner.py).

The loop hands its connection back before it awaits a poll, but
persist_snapshot, `run.trade_symbol` and `run.strategy` check one out again,
and `await agent_service.get_agent_decision(...)` then held it for the whole
model request. With enough opted-in agent runs parked on a slow reply the pool
was empty and the next checkout blocked the event loop.

Offline: a file-backed SQLite database in tmp_path (so the engine uses a real
QueuePool), an empty benchmark fetch, a stubbed regime_feature, a fake
provider with one BTC-USD quote and get_agent_decision replaced by a
coroutine; no client is built.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Trade
from app.schemas.agent import AgentDecision
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
SIDEWAYS = RegimeFeature(state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0})


def _settings(poll_interval_seconds: int = 30) -> Settings:
    return Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key="offline",
                    poll_interval_seconds=poll_interval_seconds)


class _QuotedProvider:
    async def poll(self, watchlist):
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                   timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}",
                           connect_args={"check_same_thread": False})
    assert isinstance(engine.pool, QueuePool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, strategy="agent", status="running",
                   watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: SIDEWAYS)
    monkeypatch.setattr(runner, "get_provider", lambda name: _QuotedProvider())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    yield engine
    engine.dispose()


async def test_no_connection_is_held_while_the_agent_reply_is_awaited(engine, monkeypatch):
    asked = asyncio.Event()

    async def parked_decision(*args, **kwargs):
        asked.set()
        await asyncio.Event().wait()                        # a reply that never comes

    monkeypatch.setattr(runner.agent_service, "get_agent_decision", parked_decision)

    task = runner.start_run_task(RUN_ID, _settings())
    try:
        await asyncio.wait_for(asked.wait(), 2.0)
        await asyncio.sleep(0.05)                           # let the pass reach its await
        assert not task.done()
        assert engine.pool.checkedout() == 0
    finally:
        runner.request_stop(RUN_ID)
        await asyncio.wait_for(task, 2.0)
    with engine.connect() as conn:
        assert conn.exec_driver_sql("select status from runs").scalar() == "stopped"


async def test_the_agent_decision_is_still_booked_after_the_connection_was_released(
        engine, monkeypatch):
    async def buy_decision(*args, **kwargs):
        runner._stop_flags[RUN_ID] = True                   # this poll still completes
        return AgentDecision(action="BUY", percentage=10)

    monkeypatch.setattr(runner.agent_service, "get_agent_decision", buy_decision)

    await asyncio.wait_for(runner.run_loop(RUN_ID, _settings(poll_interval_seconds=0)), 2.0)

    with sessionmaker(bind=engine)() as db:
        trades = db.query(Trade).all()
        assert [(t.enforced_action, t.enforced_percentage) for t in trades] == [("BUY", 10.0)]
        assert db.get(Run, RUN_ID).status == "stopped"
