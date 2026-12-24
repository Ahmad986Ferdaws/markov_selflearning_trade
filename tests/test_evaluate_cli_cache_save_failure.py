"""evaluate-cli survives a response cache it cannot save.

The save sits in a `finally` that runs before the report is printed, so an
OSError from it (a read-only or full data/agent_cache) aborted a finished run
with no report and no record, and replaced a Ctrl-C on its way out. The CLI now
warns on stderr and carries on. _build_policies is replaced by one returning a
scripted agent whose cache refuses every save; the run is the committed BTC
snapshot and the record is written under tmp_path, never results/.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.agent_policy import AgentStats
from app.services.data_cache import save_run_record
from app.services.evaluation import DEFAULT_POLICIES


class UnsavableCache:
    misses = 0
    hits = 0

    def __init__(self):
        self.save_attempts = 0

    def save(self) -> None:
        self.save_attempts += 1
        raise PermissionError(13, "Permission denied")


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
    agent.cache = UnsavableCache()
    agent.stats = AgentStats(strict_json=8)

    def scripted_build_policies(settings, cache_only=False, **kwargs):
        return {**DEFAULT_POLICIES, "agent": agent}, agent

    monkeypatch.setattr(evaluate_cli, "_build_policies", scripted_build_policies)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record",
                        lambda report: save_run_record(report, tmp_path))
    return agent


def test_a_failed_cache_save_still_prints_the_report_and_saves_the_record(monkeypatch, tmp_path, capsys):
    agent = _install_agent(monkeypatch, tmp_path, lambda call_number: 1.0)

    evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    captured = capsys.readouterr()
    assert agent.cache.save_attempts == 1
    assert "=== Daily Evaluation: BTC-USD ===" in captured.out
    assert "[record] saved ->" in captured.out
    assert "could not save the response cache" in captured.err
    assert "a re-run will pay for these replies again" in captured.err
    assert len(list(tmp_path.iterdir())) == 1


def test_a_failed_cache_save_does_not_replace_an_interrupt(monkeypatch, tmp_path, capsys):
    def interrupted_on_the_fourth_call(call_number):
        if call_number == 4:
            raise KeyboardInterrupt
        return 1.0

    agent = _install_agent(monkeypatch, tmp_path, interrupted_on_the_fourth_call)

    with pytest.raises(KeyboardInterrupt):
        evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    captured = capsys.readouterr()
    assert agent.cache.save_attempts == 1
    assert "could not save the response cache" in captured.err
    assert "[record] saved ->" not in captured.out
    assert list(tmp_path.iterdir()) == []       # an interrupted run writes no record
