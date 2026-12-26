"""Offline pins for the requests the legacy agent sends (app/services/agent.py).

get_agent_decision_sync is the path GET /runs/{id}/comparison and compare-cli
spend the key through, and it is a hand-copied twin of the async function.
tests/test_legacy_agent_fallbacks.py pins model, system and messages for the
ASYNC first request only; the sync first request, the sync repair request and
the async repair's model were pinned nowhere.

No network and no real key: a fake `anthropic` module is installed in
sys.modules for the duration of each test and every messages.create(**kwargs)
is recorded. The system prompt is compared against agent_service.SYSTEM_PROMPT;
its wording belongs to tests/test_legacy_agent_prompt_units.py.
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

from app.config import Settings
from app.schemas.agent import AgentDecision
from app.services import agent as agent_service
from app.services.regime import RegimeFeature

SETTINGS = Settings(_env_file=None, anthropic_api_key="offline-placeholder",
                    anthropic_model="model-under-test")
METRICS = {"symbol": "ETH-USD", "price": 5.0, "volume": None,
           "timestamp": "2026-01-05T12:00:07"}
FEATURE = RegimeFeature(state="bear", p_next={"bull": 0.1, "bear": 0.7, "sideways": 0.2})
USER = {"role": "user", "content": json.dumps({
    "symbol": "ETH-USD",
    "metrics": METRICS,
    "regime": {"state": "bear", "p_next": FEATURE.p_next},
})}
REPAIR_INSTRUCTION = "Invalid JSON. Reply with valid JSON only matching the schema."


def _install_fake_anthropic(monkeypatch, replies):
    """Fake `anthropic` whose clients serve `replies` in order as
    `.content[0].text`. Returns the list of every create(**kwargs)."""
    calls: list[dict] = []
    script = list(replies)

    def create_sync(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(text=script.pop(0))])

    async def create_async(**kwargs):
        return create_sync(**kwargs)

    class FakeAsync:
        def __init__(self, **kwargs):
            self.messages = SimpleNamespace(create=create_async)

    class FakeSync:
        def __init__(self, **kwargs):
            self.messages = SimpleNamespace(create=create_sync)

    monkeypatch.setitem(sys.modules, "anthropic",
                        SimpleNamespace(AsyncAnthropic=FakeAsync, Anthropic=FakeSync))
    return calls


def test_sync_first_request_and_repair_request_carry_the_model_prompt_and_payload(monkeypatch):
    calls = _install_fake_anthropic(
        monkeypatch, ["not json", '{"action":"SELL","percentage":40}'])

    decision = agent_service.get_agent_decision_sync(METRICS, FEATURE, "ETH-USD", SETTINGS)

    assert decision == AgentDecision(action="SELL", percentage=40.0, reasoning="")
    assert calls == [
        {
            "model": "model-under-test",
            "max_tokens": 256,
            "system": agent_service.SYSTEM_PROMPT,
            "messages": [USER],
        },
        {
            "model": "model-under-test",
            "max_tokens": 256,
            "system": agent_service.SYSTEM_PROMPT,
            "messages": [
                USER,
                {"role": "assistant", "content": "not json"},
                {"role": "user", "content": REPAIR_INSTRUCTION},
            ],
        },
    ]


async def test_async_first_request_and_repair_request_use_the_configured_model(monkeypatch):
    calls = _install_fake_anthropic(monkeypatch, ["not json", '{"action":"HOLD"}'])

    decision = await agent_service.get_agent_decision(METRICS, FEATURE, "ETH-USD", SETTINGS)

    assert decision.action == "HOLD"
    assert [(call["model"], call["max_tokens"]) for call in calls] == [
        ("model-under-test", 256)] * 2
