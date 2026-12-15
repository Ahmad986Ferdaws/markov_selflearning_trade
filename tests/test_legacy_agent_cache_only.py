"""AGENT_CACHE_ONLY must stop the legacy Claude agent from calling out.

app/config.py documents agent_cache_only as "serve ONLY the persisted response
cache, never call a live provider". The legacy agent (app/services/agent.py)
has no response cache at all, so with the flag set both entry points must
HOLD without constructing a client, and the sync path must not charge the
caller's request budget.

No network and no real key: a fake `anthropic` module is installed in
sys.modules that records every client construction and create() call.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

from app.config import Settings
from app.services import agent as agent_service
from app.services.regime import RegimeFeature

FEATURE = RegimeFeature(state="bull", p_next={"bull": 0.5, "bear": 0.2, "sideways": 0.3})
METRICS = {"price": 100.0, "volume": 5.0}
VALID_BUY = '{"action":"BUY","percentage":10,"reasoning":"live"}'


def _settings(*, cache_only: bool) -> Settings:
    return Settings(_env_file=None, anthropic_api_key="offline-placeholder",
                    allow_legacy_agent_api=True, agent_cache_only=cache_only)


def _install_fake_anthropic(monkeypatch, replies):
    """Same pattern as tests/test_legacy_agent_fallbacks.py: clients serve
    `replies` in order; constructions and create(**kwargs) calls are logged."""
    log = SimpleNamespace(constructed=[], calls=[])
    script = list(replies)

    def create_sync(**kwargs):
        log.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=script.pop(0))])

    async def create_async(**kwargs):
        return create_sync(**kwargs)

    class FakeAsync:
        def __init__(self, api_key, max_retries=None):
            log.constructed.append(("async", api_key))
            self.messages = SimpleNamespace(create=create_async)

    class FakeSync:
        def __init__(self, api_key, max_retries=None):
            log.constructed.append(("sync", api_key))
            self.messages = SimpleNamespace(create=create_sync)

    monkeypatch.setitem(sys.modules, "anthropic",
                        SimpleNamespace(AsyncAnthropic=FakeAsync, Anthropic=FakeSync))
    return log


async def test_async_cache_only_holds_without_constructing_a_client(monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch, [VALID_BUY])
    caplog.set_level(logging.WARNING, logger="app.services.agent")

    decision = await agent_service.get_agent_decision(
        METRICS, FEATURE, "BTC-USD", _settings(cache_only=True))

    assert decision.action == "HOLD"
    assert decision.percentage == 0.0
    assert "AGENT_CACHE_ONLY" in decision.reasoning
    assert log.constructed == [] and log.calls == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "AGENT_CACHE_ONLY" in warnings[0].getMessage()


def test_sync_cache_only_holds_without_a_client_or_charging_the_budget(monkeypatch):
    log = _install_fake_anthropic(monkeypatch, [VALID_BUY])
    budget_asks = []

    def request_budget() -> bool:
        budget_asks.append(1)
        return True

    decision = agent_service.get_agent_decision_sync(
        METRICS, FEATURE, "BTC-USD", _settings(cache_only=True), request_budget=request_budget)

    assert decision.action == "HOLD"
    assert decision.percentage == 0.0
    assert "AGENT_CACHE_ONLY" in decision.reasoning
    assert log.constructed == [] and log.calls == []
    assert budget_asks == []


async def test_async_without_cache_only_still_calls_the_provider_once(monkeypatch):
    log = _install_fake_anthropic(monkeypatch, [VALID_BUY])

    decision = await agent_service.get_agent_decision(
        METRICS, FEATURE, "BTC-USD", _settings(cache_only=False))

    assert (decision.action, decision.percentage) == ("BUY", 10.0)
    assert log.constructed == [("async", "offline-placeholder")]
    assert len(log.calls) == 1


def test_sync_without_cache_only_still_calls_the_provider_once(monkeypatch):
    log = _install_fake_anthropic(monkeypatch, [VALID_BUY])

    decision = agent_service.get_agent_decision_sync(
        METRICS, FEATURE, "BTC-USD", _settings(cache_only=False), request_budget=lambda: True)

    assert (decision.action, decision.percentage) == ("BUY", 10.0)
    assert log.constructed == [("sync", "offline-placeholder")]
    assert len(log.calls) == 1
