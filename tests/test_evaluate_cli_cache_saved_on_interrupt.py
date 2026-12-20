"""evaluate-cli saves the agent's response cache however the evaluation ends.

ResponseCache.save had one caller, placed after evaluate() returned, so a Ctrl-C
during a slow or paid run (or a run the engine refused) threw away every reply
already received, against the module's "a re-run is free and reproducible". The
save now sits in a `finally` and still happens exactly once. _build_policies is
replaced by one returning a scripted agent with a stub cache; the run is the
committed BTC snapshot and the record is written under tmp_path, never results/.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.agent_policy import AgentStats
from app.services.data_cache import save_run_record
from app.services.evaluation import DEFAULT_POLICIES


class StubCache:
    misses = 0
    hits = 0

    def __init__(self):
        self.saves = 0

    def save(self) -> None:
        self.saves += 1


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


def _install_agent(monkeypatch, tmp_path, policy):
    """Make evaluate-cli run `policy` as its agent; return the agent (with .calls)."""
    calls: list[object] = []

    def agent(ctx):
        calls.append(ctx)
        return policy(len(calls))

    agent.calls = calls
    agent.cache = StubCache()
    agent.stats = AgentStats(strict_json=8)

    def scripted_build_policies(settings, cache_only=False, **kwargs):
        return {**DEFAULT_POLICIES, "agent": agent}, agent

    monkeypatch.setattr(evaluate_cli, "_build_policies", scripted_build_policies)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record",
                        lambda report: save_run_record(report, tmp_path))
    return agent


def test_an_interrupt_mid_run_still_saves_the_cache_once(monkeypatch, tmp_path, capsys):
    def interrupted_on_the_fourth_call(call_number):
        if call_number == 4:
            raise KeyboardInterrupt
        return 1.0

    agent = _install_agent(monkeypatch, tmp_path, interrupted_on_the_fourth_call)

    with pytest.raises(KeyboardInterrupt):
        evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    assert len(agent.calls) == 4
    assert agent.cache.saves == 1
    assert "[record] saved ->" not in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []       # an interrupted run writes no record


def test_a_run_the_engine_refuses_still_saves_the_cache_once(monkeypatch, tmp_path, capsys):
    agent = _install_agent(monkeypatch, tmp_path, lambda call_number: 2.0)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    assert exc.value.code == 2
    assert capsys.readouterr().err.startswith("evaluate-cli: ")
    assert agent.cache.saves == 1
    assert list(tmp_path.iterdir()) == []


def test_a_normal_run_saves_the_cache_exactly_once(monkeypatch, tmp_path, capsys):
    agent = _install_agent(monkeypatch, tmp_path, lambda call_number: 1.0)

    evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    assert agent.cache.saves == 1
    assert "[record] saved ->" in capsys.readouterr().out
