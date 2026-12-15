"""The legacy agent logs an unparseable first reply before its one repair.

docs/04-agent-contract.md: "On parse failure: one repair retry, then fall back
to HOLD. Never crash the loop on bad LLM output. Log every failure." The first
failure used to be swallowed by a bare `except Exception:` in both
get_agent_decision and get_agent_decision_sync (app/services/agent.py).

No network and no real key: a fake `anthropic` module (the pattern from
tests/test_legacy_agent_fallbacks.py) serves scripted replies.
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace

from app.config import Settings
from app.schemas.agent import AgentDecision
from app.services import agent as agent_service
from app.services.regime import RegimeFeature

FEATURE = RegimeFeature(state="bull", p_next={"bull": 0.5, "bear": 0.2, "sideways": 0.3})
METRICS = {"price": 100.0, "volume": 5.0}
KEYED = Settings(_env_file=None, anthropic_api_key="offline-test-placeholder")
VALID_HOLD = '{"action":"HOLD","percentage":0,"reasoning":"ok"}'


def _install_fake_anthropic(monkeypatch, replies):
    log = SimpleNamespace(calls=0)
    script = list(replies)

    def create_sync(**kwargs):
        log.calls += 1
        return SimpleNamespace(content=[SimpleNamespace(text=script.pop(0))])

    async def create_async(**kwargs):
        return create_sync(**kwargs)

    class FakeAsync:
        def __init__(self, api_key, max_retries=None):
            self.messages = SimpleNamespace(create=create_async)

    class FakeSync:
        def __init__(self, api_key, max_retries=None):
            self.messages = SimpleNamespace(create=create_sync)

    monkeypatch.setitem(sys.modules, "anthropic",
                        SimpleNamespace(AsyncAnthropic=FakeAsync, Anthropic=FakeSync))
    return log


def _agent_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records
            if r.name == "app.services.agent" and r.levelno == logging.WARNING]


async def test_async_unparseable_first_reply_is_logged_once_then_repaired(monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch, ["not json", VALID_HOLD])
    caplog.set_level(logging.WARNING, logger="app.services.agent")

    decision = await agent_service.get_agent_decision(METRICS, FEATURE, "BTC-USD", KEYED)

    assert decision == AgentDecision(action="HOLD", percentage=0, reasoning="ok")
    assert log.calls == 2
    warnings = _agent_warnings(caplog)
    assert len(warnings) == 1
    assert "did not parse" in warnings[0].getMessage()


def test_sync_unparseable_first_reply_is_logged_once_then_repaired(monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch, ["not json", VALID_HOLD])
    caplog.set_level(logging.WARNING, logger="app.services.agent")

    decision = agent_service.get_agent_decision_sync(METRICS, FEATURE, "BTC-USD", KEYED)

    assert decision == AgentDecision(action="HOLD", percentage=0, reasoning="ok")
    assert log.calls == 2
    warnings = _agent_warnings(caplog)
    assert len(warnings) == 1
    assert "did not parse" in warnings[0].getMessage()


async def test_async_clean_first_reply_logs_nothing_at_warning(monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch, [VALID_HOLD])
    caplog.set_level(logging.WARNING, logger="app.services.agent")

    decision = await agent_service.get_agent_decision(METRICS, FEATURE, "BTC-USD", KEYED)

    assert decision.reasoning == "ok"
    assert log.calls == 1
    assert _agent_warnings(caplog) == []


def test_sync_clean_first_reply_logs_nothing_at_warning(monkeypatch, caplog):
    log = _install_fake_anthropic(monkeypatch, [VALID_HOLD])
    caplog.set_level(logging.WARNING, logger="app.services.agent")

    decision = agent_service.get_agent_decision_sync(METRICS, FEATURE, "BTC-USD", KEYED)

    assert decision.reasoning == "ok"
    assert log.calls == 1
    assert _agent_warnings(caplog) == []
