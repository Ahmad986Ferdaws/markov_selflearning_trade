"""What the legacy run loop hands the agent, and that it books the reply.

app/services/runner.py passes the TRADE symbol's truncated metrics, the regime
feature, the trade symbol, the settings and a request budget to
agent_service.get_agent_decision, and builds the TradeIntent from the answer.
The other runner tests count calls and connections but never look at what the
agent was sent: with the metrics replaced by {} the agent still answers, so
the run looks healthy while deciding blind.

Offline: in-memory StaticPool DB, empty benchmark fetch, regime_feature
patched to a fixed bear feature, a provider that polls once, and
get_agent_decision replaced by a recorder (the name the runner calls).
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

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
from app.services import agent as agent_service
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
BEAR = RegimeFeature(state="bear", p_next={"bull": 0.1, "bear": 0.7, "sideways": 0.2})
STAMP = datetime(2026, 1, 5, 12, 0, 7, tzinfo=UTC)


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    monkeypatch.setattr(runner, "get_session_factory", lambda **kwargs: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: BEAR)
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    with session_factory() as db:
        db.add(Run(id=RUN_ID, strategy="agent", status="running",
                   watchlist="ETH-USD,BTC-USD", trade_symbol="BTC-USD", cash=1000.0))
        db.commit()
    return session_factory


class _OnePollProvider:
    async def poll(self, watchlist):
        runner.request_stop(RUN_ID)           # this poll still finishes; the loop then exits
        return [
            NormalizedSnapshot(symbol="ETH-USD", price=5.0, volume=3.0,
                               timestamp=STAMP, source="test"),
            NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=None,
                               timestamp=STAMP, source="test"),
        ]


async def test_the_agent_gets_the_trade_symbols_metrics_and_its_reply_is_booked(
        factory, monkeypatch):
    calls = []

    async def get_agent_decision(metrics, feature, symbol, settings, **kwargs):
        calls.append((metrics, feature, symbol, settings, kwargs))
        return AgentDecision(action="BUY", percentage=10.0, reasoning="r")

    monkeypatch.setattr(agent_service, "get_agent_decision", get_agent_decision)
    monkeypatch.setattr(runner, "get_provider", lambda *args, **kwargs: _OnePollProvider())
    settings = Settings(_env_file=None, allow_legacy_agent_api=True,
                        anthropic_api_key="k", poll_interval_seconds=0)
    runner._stop_flags[RUN_ID] = False

    await asyncio.wait_for(runner.run_loop(RUN_ID, settings), 2.0)

    assert len(calls) == 1
    metrics, feature, symbol, sent_settings, kwargs = calls[0]
    # the TRADE symbol's snapshot, not the first one polled (ETH-USD)
    assert metrics == {"symbol": "BTC-USD", "price": 100.0, "volume": None,
                       "timestamp": "2026-01-05T12:00:07+00:00"}
    assert feature is BEAR
    assert symbol == "BTC-USD"
    assert sent_settings is settings
    assert set(kwargs) == {"request_budget"}
    assert callable(kwargs["request_budget"])
    assert kwargs["request_budget"]() is True

    with factory() as db:
        trades = db.query(Trade).all()
        assert len(trades) == 1
        trade = trades[0]
        assert trade.symbol == "BTC-USD"
        assert (trade.intent_action, trade.intent_percentage) == ("BUY", 10.0)
        assert (trade.enforced_action, trade.enforced_percentage) == ("BUY", 10.0)
        assert trade.execution_price == pytest.approx(100.8)
        assert db.get(Run, RUN_ID).status == "stopped"
