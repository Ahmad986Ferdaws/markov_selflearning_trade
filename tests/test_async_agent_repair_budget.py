"""The run loop's agent must not repair a reply once its call budget is spent.

get_agent_decision asks request_budget before the first request AND before the
one-shot JSON repair. Other tests cover the repair gate only on the sync twin;
without it on the async path every unparseable reply makes one billed request
past AGENT_MAX_CALLS. Offline: a fake `anthropic` module counts each create().
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from app.config import Settings
from app.schemas.agent import AgentDecision
from app.services.agent import get_agent_decision
from app.services.regime import RegimeFeature

FEATURE = RegimeFeature(state="bull", p_next={"bull": 0.5, "bear": 0.2, "sideways": 0.3})


def _install_fake_anthropic(monkeypatch):
    """First reply is unparseable, every later one is a valid BUY."""
    log = SimpleNamespace(creates=0)

    async def create(**kwargs):
        log.creates += 1
        text = "not json" if log.creates == 1 else '{"action":"BUY","percentage":10,"reasoning":"ok"}'
        return SimpleNamespace(content=[SimpleNamespace(text=text)])

    class FakeAsync:
        def __init__(self, **kwargs):
            self.messages = SimpleNamespace(create=create)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(AsyncAnthropic=FakeAsync))
    return log


def _budget(grants: int):
    left = [grants]

    def allow() -> bool:
        if left[0] == 0:
            return False
        left[0] -= 1
        return True

    return allow


@pytest.mark.parametrize(("grants", "expected"), [
    (1, AgentDecision(action="HOLD", percentage=0,
                      reasoning="agent call budget exhausted before repair (fail-closed)")),
    (2, AgentDecision(action="BUY", percentage=10, reasoning="ok")),
])
async def test_the_json_repair_is_made_only_when_the_budget_grants_it(monkeypatch, grants, expected):
    log = _install_fake_anthropic(monkeypatch)
    settings = Settings(_env_file=None, anthropic_api_key="offline-placeholder")

    decision = await get_agent_decision({"price": 100.0}, FEATURE, "BTC-USD", settings,
                                        request_budget=_budget(grants))

    assert decision == expected
    assert log.creates == grants
