"""AnthropicProvider.complete, pinned without the SDK or the network.

This is the hosted provider evaluate-cli spends the key through, and no test
called its complete(): the retry guarantee (AGENT_MAX_CALLS bounds billed calls
only if the SDK never retries), the client reuse and the reply extraction could
each regress silently. The `anthropic` module is replaced by a recording fake.
The request's max_tokens and temperature are deliberately not asserted.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from app.services.agent_policy import AnthropicProvider


class FakeMessages:
    def __init__(self):
        self.calls: list[dict] = []
        self.error: Exception | None = None

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(content=[SimpleNamespace(text="first"),
                                        SimpleNamespace(text="second")])


class FakeClient:
    built: list[FakeClient] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = FakeMessages()
        FakeClient.built.append(self)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr(FakeClient, "built", [])
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeClient))
    return AnthropicProvider("m", "offline-key", temperature=0.0)


def test_complete_returns_the_text_of_the_first_content_block(provider):
    assert provider.complete("SYS", "USER") == "first"


def test_the_client_is_built_once_with_sdk_retries_off_and_then_reused(provider):
    provider.complete("SYS", "USER")
    provider.complete("SYS", "USER")

    [client] = FakeClient.built
    assert client.kwargs == {"api_key": "offline-key", "max_retries": 0}
    assert provider._client is client
    assert len(client.messages.calls) == 2


def test_each_request_carries_the_model_the_system_prompt_and_one_user_message(provider):
    provider.complete("SYS", "USER")
    provider.complete("SYS", "USER")

    [client] = FakeClient.built
    for call in client.messages.calls:
        assert call["model"] == "m"
        assert call["system"] == "SYS"
        assert call["messages"] == [{"role": "user", "content": "USER"}]


def test_an_error_from_the_sdk_propagates_out_of_complete(provider):
    provider.complete("SYS", "USER")
    [client] = FakeClient.built
    client.messages.error = RuntimeError("simulated outage")

    # build_agent_policy counts the exception; complete() must not swallow it
    with pytest.raises(RuntimeError, match="simulated outage"):
        provider.complete("SYS", "USER")


def test_health_turns_an_sdk_error_into_false(provider):
    assert provider.health() is True
    [client] = FakeClient.built
    client.messages.error = RuntimeError("simulated outage")

    assert provider.health() is False
    assert len(FakeClient.built) == 1
