"""AGENT_MAX_CALLS caps the legacy POST /runs agent loop per run.

app/services/runner.py consults the legacy Claude agent once per poll when a
run is opted in (ALLOW_LEGACY_AGENT_API=true, strategy=agent). Without a
ceiling that is one billed request every poll, forever. The loop now hands
get_agent_decision a per-run request budget of settings.agent_max_calls;
past it the agent HOLDs and the loop keeps polling.

Offline: in-memory StaticPool DB, empty benchmark fetch, a fake ingestion
provider yielding one BTC-USD snapshot per poll, regime_feature patched to a
bull feature, a fake `anthropic` module counting create() calls, and
poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.schemas.snapshot import NormalizedSnapshot
from app.services import agent as agent_service
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
POLLS = 5
BULL = RegimeFeature(state="bull", p_next={"bull": 0.6, "bear": 0.1, "sideways": 0.3})
BUY_REPLY = '{"action":"BUY","percentage":10,"reasoning":"offline fake"}'


def _settings() -> Settings:
    return Settings(_env_file=None, allow_legacy_agent_api=True,
                    anthropic_api_key="offline-placeholder", agent_max_calls=2,
                    poll_interval_seconds=0)


def _install_fake_anthropic(monkeypatch):
    log = SimpleNamespace(constructed=0, creates=0)

    async def create(**kwargs):
        log.creates += 1
        return SimpleNamespace(content=[SimpleNamespace(text=BUY_REPLY)])

    class FakeAsync:
        def __init__(self, api_key, max_retries=None):
            log.constructed += 1
            self.messages = SimpleNamespace(create=create)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(AsyncAnthropic=FakeAsync))
    return log


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: BULL)
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    with session_factory() as db:
        db.add(Run(id=RUN_ID, strategy="agent", status="running",
                   watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    return session_factory


class _CountingProvider:
    def __init__(self):
        self.polls = 0

    async def poll(self, watchlist):
        self.polls += 1
        if self.polls >= POLLS:
            runner.request_stop(RUN_ID)       # this poll still finishes; the loop then exits
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1_000_000.0,
                                   timestamp=datetime(2026, 1, 5, 12, 0, self.polls), source="test")]


async def test_the_run_loop_makes_at_most_agent_max_calls_live_requests(factory, monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch)
    provider = _CountingProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)
    caplog.set_level(logging.WARNING, logger="app.services.runner")
    runner._stop_flags[RUN_ID] = False

    await asyncio.wait_for(runner.run_loop(RUN_ID, _settings()), timeout=2.0)

    assert provider.polls == POLLS
    assert log.creates == 2
    with factory() as db:
        assert db.query(Snapshot).count() == POLLS        # the later polls still ran
        assert db.query(Trade).count() == 2               # one BUY per live call; budget HOLDs book nothing
        assert db.get(Run, RUN_ID).status == "stopped"
    budget_warnings = [r for r in caplog.records
                       if r.levelno == logging.WARNING and "budget" in r.getMessage()]
    assert len(budget_warnings) == 1


async def test_get_agent_decision_with_an_empty_budget_holds_without_a_client(monkeypatch):
    log = _install_fake_anthropic(monkeypatch)

    decision = await agent_service.get_agent_decision(
        {"price": 100.0}, BULL, "BTC-USD", _settings(), request_budget=lambda: False)

    assert decision.action == "HOLD"
    assert decision.percentage == 0
    assert "budget exhausted" in decision.reasoning
    assert log.constructed == 0 and log.creates == 0
