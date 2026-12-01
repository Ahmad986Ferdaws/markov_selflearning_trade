"""The other direction of tests/test_env_example_keys.py. That file pins "no
stale key in the template"; this one pins "no setting missing from it" and
"the template changes nothing": every field of app.config.Settings appears as
a key in .env.example (so a reader can learn the agent's call ceiling and
replay-only switch exist), and loading the template yields exactly the code
defaults, which is the README's `cp .env.example .env  # all defaults work
offline` claim. The process environment outranks an env file, so every
matching variable is removed first: a developer's exported LLM_PROVIDER must
not leak into the comparison.
"""

from __future__ import annotations

import os
from pathlib import Path

import app
from app.config import Settings

ROOT = Path(app.__file__).resolve().parent.parent
ENV_EXAMPLE = ROOT / ".env.example"


def _template_keys() -> list[str]:
    """The KEY of every non-blank, non-comment `KEY=value` line."""
    keys: list[str] = []
    for raw in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f".env.example line is not KEY=value: {raw!r}"
        keys.append(line.partition("=")[0].strip())
    return keys


def _clear_settings_from_the_environment(monkeypatch) -> None:
    """Settings matches variable names case-insensitively, so drop every spelling."""
    fields = set(Settings.model_fields)
    for name in list(os.environ):
        if name.lower() in fields:
            monkeypatch.delenv(name)


def test_every_settings_field_is_a_key_in_the_template():
    keys = {key.lower() for key in _template_keys()}
    missing = [name for name in Settings.model_fields if name not in keys]
    assert missing == [], f"settings missing from .env.example: {missing}"


def test_the_agent_safety_knobs_are_listed_with_their_fail_closed_defaults():
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    assert "AGENT_MAX_CALLS=64" in lines
    assert "AGENT_CACHE_ONLY=false" in lines


def test_loading_the_template_yields_exactly_the_code_defaults(monkeypatch):
    _clear_settings_from_the_environment(monkeypatch)
    from_template = Settings(_env_file=ENV_EXAMPLE)
    defaults = Settings(_env_file=None)
    differing = {
        name: (getattr(from_template, name), getattr(defaults, name))
        for name in Settings.model_fields
        if getattr(from_template, name) != getattr(defaults, name)
    }
    assert differing == {}, f".env.example overrides code defaults (template, default): {differing}"


def test_an_exported_variable_cannot_leak_into_the_comparison(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("regime_k", "0.9")
    _clear_settings_from_the_environment(monkeypatch)
    loaded = Settings(_env_file=ENV_EXAMPLE)
    assert (loaded.llm_provider, loaded.regime_k) == ("none", 0.5)
