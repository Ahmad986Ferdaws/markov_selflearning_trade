"""A cached agent reply belongs to one provider, one model and one system prompt.

The cache file name is not enough to keep two models apart: evaluate-cli maps
':' and '/' to '-', so models 'a:b' and 'a-b' share one file and only the key
built in build_agent_policy separates them. Fully offline: the providers here
are counting fakes.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.services.agent_policy import ResponseCache, build_agent_policy
from app.services.evaluation import PolicyContext

CONTEXT = PolicyContext(state="bull", prev_pos=0.0, p_next=np.array([1.0, 0.0, 0.0]), day_index=0)

# (provider id, model, system prompt)
BASE = ("provider-one", "a:b", "prompt one")


class CountingProvider:
    """Always answers with its own position, and counts how often it is asked."""

    def __init__(self, provider_id: str, model: str, position: float):
        self.id = provider_id
        self.model = model
        self.position = position
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return f'{{"position": {self.position}}}'


@pytest.mark.parametrize("variant", [
    pytest.param(("provider-two", "a:b", "prompt one"), id="provider-id"),
    pytest.param(("provider-one", "a-b", "prompt one"), id="model"),
    pytest.param(("provider-one", "a:b", "prompt two"), id="system-prompt"),
])
def test_a_cached_reply_is_not_served_to_another_provider_model_or_prompt(variant):
    cache = ResponseCache()
    first = CountingProvider(*BASE[:2], position=0.25)
    other = CountingProvider(*variant[:2], position=0.75)
    ask_first = build_agent_policy(first, cache=cache, system=BASE[2])
    ask_other = build_agent_policy(other, cache=cache, system=variant[2])

    assert ask_first(CONTEXT) == 0.25
    assert ask_other(CONTEXT) == 0.75
    assert (first.calls, other.calls) == (1, 1)

    # the same identity is still a cache hit: no new call, the same answer
    assert ask_first(CONTEXT) == 0.25
    assert (first.calls, other.calls) == (1, 1)
