"""OllamaProvider accepts Ollama's own scheme-less OLLAMA_HOST form.

Settings has no env prefix, so `ollama_host` reads the same OLLAMA_HOST
variable the Ollama daemon and CLI use, whose documented form is host[:port]
with no scheme (OLLAMA_HOST=0.0.0.0:11434, 127.0.0.1:11435). The provider used
to keep that value as it was and post to "127.0.0.1:11434/api/chat", which
httpx rejects before any connection, so a running local Ollama was reported as
unreachable. A value without a scheme now gets `http://` (and Ollama's default
port 11434 when it names none); a value with a scheme is left as it was.

Offline: httpx.post is replaced by a recorder; nothing connects.
"""

from __future__ import annotations

import httpx
import pytest

from app.config import Settings
from app.services.agent_policy import OllamaProvider, make_provider


@pytest.mark.parametrize(("given", "expected"), [
    ("127.0.0.1:11434", "http://127.0.0.1:11434"),
    ("0.0.0.0", "http://0.0.0.0:11434"),
    ("localhost:11435/", "http://localhost:11435"),
])
def test_a_host_without_a_scheme_gets_http_and_the_default_port_when_it_has_none(
        given, expected):
    assert OllamaProvider("m", given).host == expected


@pytest.mark.parametrize(("given", "expected"), [
    (" http://h:1/ ", "http://h:1"),
    ("https://ollama.example", "https://ollama.example"),
    ("http://localhost:11434", "http://localhost:11434"),
])
def test_a_host_with_a_scheme_is_only_stripped_and_gets_no_port(given, expected):
    assert OllamaProvider("m", given).host == expected


def test_complete_posts_to_the_normalised_url(monkeypatch):
    urls: list[str] = []

    class _Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return {"message": {"content": "ok"}}

    def recorder(url, **_kwargs):
        urls.append(url)
        return _Response()

    monkeypatch.setattr(httpx, "post", recorder)

    assert OllamaProvider("m", "127.0.0.1:11434").complete("SYS", "USER") == "ok"
    assert urls == ["http://127.0.0.1:11434/api/chat"]


def test_make_provider_normalises_the_ollama_host_environment_variable(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")

    provider = make_provider(Settings(_env_file=None, llm_provider="ollama"))

    assert isinstance(provider, OllamaProvider)
    assert provider.host == "http://127.0.0.1:11434"
