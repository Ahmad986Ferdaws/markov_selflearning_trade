"""LLM_PROVIDER is checked when settings load.

app/config.py accepted any string, and make_provider
(app/services/agent_policy.py) treats an unknown name as "agent disabled": a
typo such as LLM_PROVIDER=antropic in .env made evaluate-cli run the whole
evaluation without the agent that was asked for, write a record and exit 0.
The value is now one of 'none', 'anthropic', 'ollama' (case and surrounding
spaces ignored, as for REGIME_MODE); anything else fails at load with an error
that names the variable and never a key.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, settings_error_text

REFUSAL = "LLM_PROVIDER: Input should be 'none', 'anthropic' or 'ollama'"
KEY = "offline-placeholder-key-value"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("LLM_PROVIDER", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("value", ["antropic", "claude", "openai", "binance"])
def test_an_unknown_provider_name_is_refused_by_name(value):
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, llm_provider=value)
    assert settings_error_text(excinfo.value) == REFUSAL


@pytest.mark.parametrize(("value", "stored"), [
    (" Ollama ", "ollama"),
    (" None ", "none"),
    ("ANTHROPIC", "anthropic"),
])
def test_case_and_surrounding_spaces_are_ignored_and_the_stored_value_is_normalised(value, stored):
    assert Settings(_env_file=None, llm_provider=value).llm_provider == stored


def test_the_default_is_still_none():
    assert Settings(_env_file=None).llm_provider == "none"


def test_a_typo_from_the_environment_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "antropic")
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)
    assert settings_error_text(excinfo.value) == REFUSAL


def test_an_empty_value_in_the_environment_still_means_unset(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "")
    assert Settings(_env_file=None).llm_provider == "none"


def test_the_error_never_contains_a_key_set_alongside(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("LLM_PROVIDER", "antropic")
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)
    assert settings_error_text(excinfo.value) == REFUSAL
    assert KEY not in settings_error_text(excinfo.value)
    assert KEY not in str(excinfo.value)
