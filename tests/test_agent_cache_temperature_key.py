"""A cached agent reply belongs to one sampling temperature.

AGENT_TEMPERATURE reaches the provider, but the cache key covered only the
provider id, the model, the system prompt and the prompt, and the cache file is
named by provider and model. A re-run after changing the temperature was
therefore served the old temperature's replies as the new run's agent row. The
key now includes a non-default temperature; at the default 0.0 it is unchanged,
so caches already on disk stay valid. Fully offline: counting fake providers.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from app.services.agent_policy import (
    SYSTEM_PROMPT,
    ResponseCache,
    _format_context,
    build_agent_policy,
)
from app.services.evaluation import PolicyContext

CONTEXT = PolicyContext(state="bull", prev_pos=0.0, p_next=np.array([1.0, 0.0, 0.0]), day_index=0)


class TemperatureProvider:
    """Answers with its own temperature as the position, and counts its calls."""

    id = "provider-one"
    model = "model-one"

    def __init__(self, temperature: float):
        self.temperature = temperature
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return f'{{"position": {self.temperature}}}'


class ProviderWithoutTemperature:
    id = "provider-one"
    model = "model-one"

    def __init__(self):
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return '{"position": 0.5}'


def test_a_reply_cached_at_one_temperature_is_not_served_at_another():
    cache = ResponseCache()
    cold, hot = TemperatureProvider(0.0), TemperatureProvider(1.0)

    assert build_agent_policy(cold, cache=cache)(CONTEXT) == 0.0
    assert build_agent_policy(hot, cache=cache)(CONTEXT) == 1.0

    assert (cold.calls, hot.calls) == (1, 1)
    assert len(cache._d) == 2


def test_the_same_temperature_twice_is_one_call():
    for temperature in (0.0, 1.0):
        cache = ResponseCache()
        first, second = TemperatureProvider(temperature), TemperatureProvider(temperature)

        assert build_agent_policy(first, cache=cache)(CONTEXT) == temperature
        assert build_agent_policy(second, cache=cache)(CONTEXT) == temperature

        assert (first.calls, second.calls) == (1, 0)
        assert len(cache._d) == 1


def test_a_provider_without_a_temperature_attribute_still_works():
    cache = ResponseCache()
    provider = ProviderWithoutTemperature()
    policy = build_agent_policy(provider, cache=cache)

    assert policy(CONTEXT) == 0.5
    assert policy(CONTEXT) == 0.5
    assert provider.calls == 1
    # and it shares its key with an explicit default temperature
    assert build_agent_policy(TemperatureProvider(0.0), cache=cache)(CONTEXT) == 0.5


def test_the_key_at_the_default_temperature_is_the_one_already_on_disk():
    cache = ResponseCache()
    provider = TemperatureProvider(0.0)
    build_agent_policy(provider, cache=cache)(CONTEXT)

    user = json.dumps(_format_context(CONTEXT), sort_keys=True)
    expected = hashlib.sha256(
        f"{provider.id}|{provider.model}|{SYSTEM_PROMPT}|{user}".encode()).hexdigest()
    assert list(cache._d) == [expected]
