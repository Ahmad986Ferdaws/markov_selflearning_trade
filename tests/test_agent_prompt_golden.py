"""The exact bytes of the agent's prompt, and the cache key built from them.

The module promises that replies are "cached by a hash of the exact prompt" and
that a re-run is free and byte-identical. Nothing pinned those bytes: dropping
sort_keys, or changing the 0.05 forecast bucket or the 0.1 position bucket,
passed the whole suite while silently changing every persisted cache key (every
--cache-only replay would hold, every live re-run would bill again). The
literal below was produced by the current code. Fully offline: a recording fake.
"""

from __future__ import annotations

import hashlib

import numpy as np

from app.services import agent_policy
from app.services.agent_policy import ResponseCache, build_agent_policy
from app.services.evaluation import PolicyContext

GOLDEN_USER = ('{"current_position": 0.3, "forecast_next_regime": {"bear": 0.25, "bull": 0.65, '
               '"sideways": 0.1}, "most_likely_next": "bull", "today_regime": "bull"}')


class RecordingProvider:
    id = "ollama"
    model = "qwen2.5:7b"

    def __init__(self):
        self.requests: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.requests.append((system, user))
        return '{"position": 0.5}'


def _context(p_next, prev_pos=0.34, day_index=7) -> PolicyContext:
    return PolicyContext(state="bull", prev_pos=prev_pos, p_next=np.array(p_next), day_index=day_index)


def test_the_prompt_the_provider_receives_is_byte_for_byte_the_golden_text():
    provider = RecordingProvider()
    policy = build_agent_policy(provider, cache=ResponseCache())

    assert policy(_context([0.63, 0.25, 0.12])) == 0.5

    # sorted keys at both levels; 0.63 -> 0.65 and 0.12 -> 0.1 are the 0.05
    # forecast bucket, 0.34 -> 0.3 the 0.1 position bucket
    assert provider.requests == [(agent_policy.SYSTEM_PROMPT, GOLDEN_USER)]


def test_the_cache_key_is_the_sha256_of_provider_model_system_prompt_and_that_text():
    provider = RecordingProvider()
    policy = build_agent_policy(provider, cache=ResponseCache())
    policy(_context([0.63, 0.25, 0.12]))

    expected = hashlib.sha256(
        f"ollama|qwen2.5:7b|{agent_policy.SYSTEM_PROMPT}|{GOLDEN_USER}".encode()).hexdigest()
    assert list(policy.cache._d) == [expected]


def test_a_context_inside_the_same_buckets_is_a_cache_hit_and_another_bucket_is_a_miss():
    provider = RecordingProvider()
    policy = build_agent_policy(provider, cache=ResponseCache())
    policy(_context([0.63, 0.25, 0.12]))

    policy(_context([0.64, 0.24, 0.12], prev_pos=0.31, day_index=99))
    assert len(provider.requests) == 1          # same buckets: served from the cache
    assert (policy.cache.hits, policy.cache.misses) == (1, 1)

    policy(_context([0.58, 0.30, 0.12]))        # bull bucket 0.6
    assert len(provider.requests) == 2
    assert provider.requests[1][1] != GOLDEN_USER
    assert len(policy.cache._d) == 2
