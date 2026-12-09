"""run_loop never calls the agent for a stored strategy='agent' row unless opted in.

The route guard refuses to create an agent run while allow_legacy_agent_api is
off, but a row created earlier (or written straight to the database) still
says strategy='agent'. run_loop (app/services/runner.py) is the second line of
defence: without the opt-in it logs a warning and trades the baseline decision
instead of spending the key. No test executed that fallback or the opted-in
agent call, so removing the guard would have passed the suite.

Offline: in-memory StaticPool database behind get_session_factory, an empty
benchmark fetch, a fixed bull regime feature, a provider that returns one
snapshot per poll, and runner.agent_service.get_agent_decision replaced by a
recorder, so no Anthropic client is ever constructed.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Trade
from app.schemas.agent import AgentDecision
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
REFUSED = "strategy=agent refused (legacy agent API disabled); using baseline decision"


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, strategy="agent", status="running", watchlist="BTC-USD",
                   trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: RegimeFeature(
        state="bull", p_next={"bull": 0.5, "sideways": 0.3, "bear": 0.2}))
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    monkeypatch.setattr(runner, "get_provider", lambda name: _OneSnapshotProvider())
    return session_factory


@pytest.fixture
def agent_calls(monkeypatch):
    calls: list[str] = []

    # **_kwargs: the runner may pass keyword options (e.g. a per-run call budget).
    async def recorder(_metrics, _feature, symbol, _settings, **_kwargs):
        calls.append(symbol)
        return AgentDecision(action="BUY", percentage=5.0)

    monkeypatch.setattr(runner.agent_service, "get_agent_decision", recorder)
    return calls


class _OneSnapshotProvider:
    async def poll(self, watchlist):
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                   timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]


async def _first_trade(factory, settings: Settings) -> Trade:
    """Run the loop until it has booked one trade, stop it, return that trade."""
    task = runner.start_run_task(RUN_ID, settings)
    try:
        for _ in range(200):
            with factory() as db:
                if db.query(Trade).count():
                    break
            await asyncio.sleep(0.01)
        else:
            pytest.fail("the loop never booked a trade")
        runner.request_stop(RUN_ID)
        await asyncio.wait_for(task, 2.0)
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    with factory() as db:
        [trade] = db.query(Trade).all()
        db.expunge(trade)
    return trade


async def test_a_stored_agent_row_trades_the_baseline_without_the_opt_in(
        factory, agent_calls, caplog):
    settings = Settings(_env_file=None, allow_legacy_agent_api=False, poll_interval_seconds=30)

    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        trade = await _first_trade(factory, settings)

    assert agent_calls == []                                # the key was never spent
    assert (trade.intent_action, trade.intent_percentage) == ("BUY", 15.0)  # baseline bull
    assert REFUSED in caplog.text


async def test_an_opted_in_agent_row_calls_the_agent_once_and_trades_its_decision(
        factory, agent_calls, caplog):
    settings = Settings(_env_file=None, allow_legacy_agent_api=True, poll_interval_seconds=30)

    with caplog.at_level(logging.WARNING, logger=runner.__name__):
        trade = await _first_trade(factory, settings)

    assert agent_calls == ["BTC-USD"]
    assert (trade.intent_action, trade.intent_percentage) == ("BUY", 5.0)
    assert REFUSED not in caplog.text
