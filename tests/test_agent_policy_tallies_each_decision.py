"""A policy call records the parse tier of the decision it returns.

tests/test_agent_stats_and_bucket.py calls AgentStats.tally() by hand and the
parse tests call _parse_position directly, so nothing checked that the policy
built by build_agent_policy counts its own decisions: with `stats.tally(tier)`
removed, the suite stayed green and every run reported 0 decisions. The
provenance histogram evaluate-cli prints, and its held-decisions warning, are
read from these counters.

Offline: the provider is a fake that answers from the prompt's regime.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

from app.services.agent_policy import LLMProvider, build_agent_policy
from app.services.evaluation import PolicyContext

REPLIES = {
    "bull": '{"position": 0.5}',       # strict_json
    "bear": "Position: 0.4",           # salvaged_labeled
    "sideways": "0.3",                 # salvaged_single_number
    "odd": "no idea",                  # unparseable_hold
}


class FakeProvider(LLMProvider):
    id = "fake"
    model = "m"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str, **kwargs) -> str:
        self.calls += 1
        regime = json.loads(user)["today_regime"]
        if regime not in REPLIES:
            raise RuntimeError("provider is down")
        return REPLIES[regime]


def test_every_decision_is_counted_under_the_tier_it_was_parsed_at():
    provider = FakeProvider()
    policy = build_agent_policy(provider)
    states = ["bull", "bull", "bull", "bear", "bear", "sideways", "odd", "down", "down"]

    positions = [
        policy(PolicyContext(state=state, prev_pos=0.2, p_next=np.array([0.6, 0.2, 0.2]),
                             day_index=i))
        for i, state in enumerate(states)
    ]

    assert positions == [0.5, 0.5, 0.5, 0.4, 0.4, 0.3, 0.2, 0.2, 0.2]
    assert dataclasses.asdict(policy.stats) == {
        "errors": 2, "strict_json": 3, "salvaged_labeled": 2, "salvaged_single_number": 1,
        "unparseable_hold": 1, "budget_holds": 0, "cache_only_holds": 0,
    }
    assert policy.stats.decisions == 9
    # a cached reply is tallied again without a request; a failed call is not cached
    assert provider.calls == 6
    assert (policy.cache.hits, policy.cache.misses) == (3, 6)
