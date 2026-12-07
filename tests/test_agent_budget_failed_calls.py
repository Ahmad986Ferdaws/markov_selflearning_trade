"""A provider call that FAILS still spends the agent's call budget.

ResponseCache.get_or_call counts a miss before it calls the provider and
stores nothing when the call raises, so a provider that is down is retried
for the same context only until the ceiling is reached; after that
build_agent_policy holds the previous position without calling. If the miss
were counted after the call instead, a dead provider would be called once per
decision for the whole run, on the user's key, with the ceiling never reached.

Offline: the provider is a fake whose `complete` raises and counts its calls.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from app.services.agent_policy import ResponseCache, build_agent_policy
from app.services.evaluation import PolicyContext

LOGGER = "app.services.agent_policy"


class DownProvider:
    id, model = "down", "down-1"

    def __init__(self):
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        raise RuntimeError("provider is down")


def _ctx(state="bull", prev=0.4, p=(0.6, 0.2, 0.2), i=0) -> PolicyContext:
    return PolicyContext(state=state, prev_pos=prev, p_next=np.array(p, dtype=float), day_index=i)


def _budget_warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records
            if r.name == LOGGER and r.levelno == logging.WARNING and "budget" in r.getMessage()]


def test_failed_calls_for_the_same_context_stop_at_the_ceiling_then_hold():
    provider = DownProvider()
    cache = ResponseCache()
    fn = build_agent_policy(provider, cache, max_unique_calls=2)
    outputs = [fn(_ctx(prev=0.4, i=i)) for i in range(4)]     # the SAME context four times
    assert outputs == [0.4, 0.4, 0.4, 0.4]                    # every decision held prev_pos
    assert provider.calls == 2                                # retried only up to the ceiling
    assert fn.stats.errors == 2                               # the two calls that raised
    assert fn.stats.budget_holds == 2                         # the two that were never made
    assert fn.stats.decisions == 4
    assert (cache.misses, cache.hits) == (2, 0)               # a failure is a miss, and is not stored
    assert fn.stats.strict_json == fn.stats.unparseable_hold == fn.stats.cache_only_holds == 0


def test_a_zero_ceiling_makes_no_call_and_warns_about_the_budget_once(caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    provider = DownProvider()
    fn = build_agent_policy(provider, ResponseCache(), max_unique_calls=0)
    assert fn(_ctx(prev=0.4)) == 0.4
    assert provider.calls == 0
    assert fn.stats.budget_holds == 1
    assert fn(_ctx(state="bear", prev=0.1)) == 0.1
    assert fn(_ctx(state="sideways", prev=0.9)) == 0.9
    assert provider.calls == 0
    assert (fn.stats.budget_holds, fn.stats.errors, fn.stats.decisions) == (3, 0, 3)
    [warning] = _budget_warnings(caplog)                      # once, not once per decision
    assert "exhausted" in warning.getMessage()


def test_cache_only_is_checked_before_the_budget():
    provider = DownProvider()
    fn = build_agent_policy(provider, ResponseCache(), max_unique_calls=0, cache_only=True)
    assert fn(_ctx(prev=0.4)) == 0.4
    assert provider.calls == 0
    assert fn.stats.cache_only_holds == 1
    assert fn.stats.budget_holds == 0
    assert fn.stats.decisions == 1


@pytest.mark.parametrize("ceiling", [-1, -3])
def test_a_negative_ceiling_behaves_like_zero(ceiling, caplog):
    caplog.set_level(logging.WARNING, logger=LOGGER)
    provider = DownProvider()
    fn = build_agent_policy(provider, ResponseCache(), max_unique_calls=ceiling)
    assert fn(_ctx(prev=0.4)) == 0.4
    assert provider.calls == 0
    assert (fn.stats.budget_holds, fn.stats.errors, fn.stats.decisions) == (1, 0, 1)
    assert len(_budget_warnings(caplog)) == 1
