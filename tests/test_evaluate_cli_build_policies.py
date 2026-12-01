"""evaluate-cli's provider wiring (app/cli/evaluate.py::_build_policies).

This function decides whether a billed provider is called at all: a disabled
provider adds nothing, an unreachable one is dropped with a printed line, and
cache-only replay must skip even the health probe. None of it had a test.

Everything here is offline: make_provider is patched to return a stub that only
records calls, and CACHE_DIR points at tmp_path so data/agent_cache/ is never
read or written.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services import agent_policy
from app.services.evaluation import DEFAULT_POLICIES, PolicyContext


class StubProvider:
    id = "stub"
    model = "a:b/c"

    def __init__(self, healthy: bool = True):
        self.healthy = healthy
        self.health_calls = 0
        self.complete_calls = 0

    def health(self) -> bool:
        self.health_calls += 1
        return self.healthy

    def complete(self, system: str, user: str) -> str:
        self.complete_calls += 1
        return '{"position": 1.0}'


def _settings(**overrides) -> Settings:
    # explicit kwargs outrank any exported AGENT_* / LLM_PROVIDER in the shell
    values = dict(llm_provider="none", agent_cache_only=False, agent_max_calls=64)
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _wire(monkeypatch, tmp_path, provider):
    monkeypatch.setattr(agent_policy, "make_provider", lambda settings: provider)
    monkeypatch.setattr(agent_policy, "CACHE_DIR", tmp_path)


def _context() -> PolicyContext:
    return PolicyContext(state="bull", prev_pos=0.25, p_next=np.array([0.6, 0.3, 0.1]), day_index=7)


# --- (1) provider disabled ---------------------------------------------------------
def test_no_provider_returns_a_copy_of_the_default_policies(monkeypatch, tmp_path, capsys):
    _wire(monkeypatch, tmp_path, None)
    policies, agent = evaluate_cli._build_policies(_settings())
    assert agent is None
    assert list(policies) == list(DEFAULT_POLICIES)
    assert policies == DEFAULT_POLICIES and policies is not DEFAULT_POLICIES
    policies["agent"] = lambda ctx: 1.0                  # mutating the result ...
    assert "agent" not in DEFAULT_POLICIES               # ... leaves the registry alone
    assert capsys.readouterr().out == ""
    assert list(tmp_path.iterdir()) == []


# --- (2) provider unreachable ------------------------------------------------------
def test_unreachable_provider_runs_without_the_agent_and_says_so(monkeypatch, tmp_path, capsys):
    provider = StubProvider(healthy=False)
    _wire(monkeypatch, tmp_path, provider)
    policies, agent = evaluate_cli._build_policies(_settings())
    assert agent is None
    assert "agent" not in policies and list(policies) == list(DEFAULT_POLICIES)
    out = capsys.readouterr().out
    assert "provider 'stub' unreachable; running WITHOUT the agent" in out
    assert "[agent] enabled" not in out
    assert provider.health_calls == 1 and provider.complete_calls == 0


# --- (3) --cache-only: replay, no probe, no live call --------------------------------
def test_cache_only_flag_never_probes_or_calls_the_provider(monkeypatch, tmp_path, capsys):
    provider = StubProvider(healthy=False)               # unreachable: replay must not care
    _wire(monkeypatch, tmp_path, provider)
    policies, agent = evaluate_cli._build_policies(_settings(), cache_only=True)
    out = capsys.readouterr().out
    assert "CACHE-ONLY replay" in out and "health check" not in out
    assert policies["agent"] is agent and agent is not None
    assert list(policies) == [*DEFAULT_POLICIES, "agent"]
    # a decision on an empty cache holds the prior position instead of calling out
    assert agent(_context()) == 0.25
    assert agent.stats.cache_only_holds == 1
    assert provider.health_calls == 0 and provider.complete_calls == 0


# --- (4) AGENT_CACHE_ONLY in settings is the same switch -----------------------------
def test_agent_cache_only_setting_has_the_same_effect_as_the_flag(monkeypatch, tmp_path, capsys):
    provider = StubProvider(healthy=False)
    _wire(monkeypatch, tmp_path, provider)
    policies, agent = evaluate_cli._build_policies(_settings(agent_cache_only=True), cache_only=False)
    out = capsys.readouterr().out
    assert "CACHE-ONLY replay" in out and "health check" not in out
    assert policies["agent"] is agent and agent is not None
    assert agent(_context()) == 0.25
    assert agent.stats.cache_only_holds == 1
    assert provider.health_calls == 0 and provider.complete_calls == 0


# --- (5) cache file name -------------------------------------------------------------
@pytest.mark.parametrize("cache_only", [False, True])
def test_cache_file_is_named_after_provider_and_sanitised_model(monkeypatch, tmp_path, capsys, cache_only):
    _wire(monkeypatch, tmp_path, StubProvider())
    _, agent = evaluate_cli._build_policies(_settings(), cache_only=cache_only)
    assert agent.cache.path == tmp_path / "stub_a-b-c.json"       # ':' and '/' replaced
    assert "[agent] enabled (cache: 0 prior responses)" in capsys.readouterr().out


# --- (6) the call budget reaches the policy builder ----------------------------------
@pytest.mark.parametrize("cache_only", [False, True])
def test_agent_max_calls_and_replay_mode_reach_build_agent_policy(monkeypatch, tmp_path, cache_only):
    provider = StubProvider()
    _wire(monkeypatch, tmp_path, provider)
    seen = {}

    def recording_builder(got_provider, cache, **kwargs):
        seen.update(provider=got_provider, cache=cache, **kwargs)
        return lambda ctx: 0.0

    monkeypatch.setattr(agent_policy, "build_agent_policy", recording_builder)
    policies, agent = evaluate_cli._build_policies(_settings(agent_max_calls=7), cache_only=cache_only)
    assert seen["provider"] is provider
    assert seen["max_unique_calls"] == 7
    assert seen["cache_only"] is cache_only
    assert seen["cache"].path == tmp_path / "stub_a-b-c.json"
    assert policies["agent"] is agent
