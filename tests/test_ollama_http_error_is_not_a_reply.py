"""An Ollama HTTP error is an error, never read as the model's reply.

OllamaProvider.complete (app/services/agent_policy.py) calls
`resp.raise_for_status()` before it reads the body. The only test of that
method gave its fake response a raise_for_status that does nothing, so
dropping the line passed the suite: the body of an error response would then
be parsed as the answer, counted as a clean reply and cached.

Honest limit: a real Ollama error body has no message.content, so today the
next line would raise KeyError anyway. This pins the fail-closed line with a
response whose body does parse, not a bug seen in the wild.

Offline: httpx.post is replaced; nothing is sent.
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from app.services.agent_policy import OllamaProvider, build_agent_policy
from app.services.evaluation import PolicyContext


class _ErrorResponse:
    """A 500 whose body would parse as a full-exposure reply."""

    def raise_for_status(self) -> None:
        raise httpx.HTTPStatusError("500 Internal Server Error", request=None, response=None)

    def json(self) -> dict:
        return {"message": {"content": '{"position": 1.0}'}}


@pytest.fixture
def provider(monkeypatch) -> OllamaProvider:
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _ErrorResponse())
    return OllamaProvider("m", "http://h:1")


def test_complete_raises_the_http_error_instead_of_returning_the_body(provider):
    with pytest.raises(httpx.HTTPStatusError, match="500 Internal Server Error"):
        provider.complete("SYS", "USER")


def test_the_health_probe_reports_an_http_error_as_unhealthy(provider):
    assert provider.health() is False


def test_the_agent_policy_holds_counts_an_error_and_caches_nothing(provider):
    policy = build_agent_policy(provider)
    ctx = PolicyContext(state="bull", prev_pos=0.25, p_next=np.array([0.6, 0.2, 0.2]), day_index=0)

    assert policy(ctx) == 0.25
    assert (policy.stats.errors, policy.stats.strict_json) == (1, 0)
    assert policy.cache._d == {}
