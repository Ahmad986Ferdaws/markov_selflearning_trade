"""make_provider builds the provider from the configured model, host and key.

The existing tests construct the providers directly or check only the type
make_provider returns, so OLLAMA_MODEL, OLLAMA_HOST, AGENT_TEMPERATURE (for
Ollama) and ANTHROPIC_MODEL could stop reaching the provider with the suite
green: a different model would be called, and the response cache named after
it, than the one configured.

Offline: the providers are only constructed; complete() and health() are never
called. The Anthropic provider's temperature is left unasserted on purpose.
"""

from __future__ import annotations

from types import SimpleNamespace

from app.config import Settings
from app.services.agent_policy import AnthropicProvider, OllamaProvider, make_provider


def test_the_ollama_provider_gets_the_configured_model_host_and_temperature():
    provider = make_provider(Settings(_env_file=None, llm_provider="ollama",
                                      ollama_model="llama3:8b",
                                      ollama_host="http://box:1234/",
                                      agent_temperature=0.3))

    assert isinstance(provider, OllamaProvider)
    assert (provider.model, provider.host, provider.temperature) == (
        "llama3:8b", "http://box:1234", 0.3)


def test_the_anthropic_provider_gets_the_configured_model_and_key_and_builds_no_client():
    provider = make_provider(Settings(_env_file=None, llm_provider="anthropic",
                                      anthropic_api_key="k-test",
                                      anthropic_model="claude-x"))

    assert isinstance(provider, AnthropicProvider)
    assert provider.model == "claude-x"
    assert provider._api_key == "k-test"
    assert provider._client is None            # nothing built, nothing sent


def test_settings_that_name_only_the_provider_fall_back_to_the_ollama_defaults():
    provider = make_provider(SimpleNamespace(llm_provider="ollama"))

    assert isinstance(provider, OllamaProvider)
    assert (provider.model, provider.host, provider.temperature) == (
        "qwen2.5:7b", "http://localhost:11434", 0.0)
