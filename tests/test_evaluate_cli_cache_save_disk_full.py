"""evaluate-cli survives every OSError a cache save can raise, not only EACCES.

tests/test_evaluate_cli_cache_save_failure.py raises PermissionError alone, so
a handler narrowed to `except PermissionError` would pass it while a full disk
(ENOSPC), a cache path that is a directory, or a vanished cache folder would
again cost a finished run its report and record. Each of those is raised here,
and a ValueError is shown NOT to be swallowed, so the handler is pinned from
both sides. The run is the committed BTC snapshot; the record goes under
tmp_path, never results/, and nothing touches data/agent_cache.
"""

from __future__ import annotations

import errno

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.agent_policy import AgentStats
from app.services.data_cache import save_run_record
from app.services.evaluation import DEFAULT_POLICIES


class FailingCache:
    misses = 0
    hits = 0

    def __init__(self, error: Exception):
        self.error = error
        self.save_attempts = 0

    def save(self) -> None:
        self.save_attempts += 1
        raise self.error


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


def _install_agent(monkeypatch, tmp_path, error):
    """Make evaluate-cli run a fully invested agent whose cache save raises `error`."""
    def agent(ctx):
        return 1.0

    agent.cache = FailingCache(error)
    agent.stats = AgentStats(strict_json=8)
    records: list[object] = []

    def scripted_build_policies(settings, cache_only=False, **kwargs):
        return {**DEFAULT_POLICIES, "agent": agent}, agent

    def recording_save_run_record(report, **kwargs):
        records.append(report)
        return save_run_record(report, tmp_path)

    monkeypatch.setattr(evaluate_cli, "_build_policies", scripted_build_policies)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record", recording_save_run_record)
    return agent, records


@pytest.mark.parametrize("error", [
    OSError(errno.ENOSPC, "No space left on device"),
    IsADirectoryError(21, "Is a directory"),
    FileNotFoundError(2, "No such file or directory"),
], ids=["disk_full", "is_a_directory", "file_not_found"])
def test_any_oserror_from_the_cache_save_still_prints_the_report_and_saves_the_record(
        monkeypatch, tmp_path, capsys, error):
    agent, records = _install_agent(monkeypatch, tmp_path, error)

    assert evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"]) is None

    captured = capsys.readouterr()
    assert agent.cache.save_attempts == 1
    assert "=== Daily Evaluation: BTC-USD ===" in captured.out
    assert len(records) == 1
    assert f"[agent] WARNING: could not save the response cache ({error})" in captured.err
    assert error.strerror in captured.err
    assert "a re-run will pay for these replies again" in captured.err
    assert len(list(tmp_path.iterdir())) == 1


def test_a_cache_save_error_that_is_not_an_oserror_is_not_swallowed(monkeypatch, tmp_path, capsys):
    agent, records = _install_agent(monkeypatch, tmp_path, ValueError("cache entry is not serialisable"))

    with pytest.raises(ValueError, match="cache entry is not serialisable"):
        evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])

    captured = capsys.readouterr()
    assert agent.cache.save_attempts == 1
    assert "could not save the response cache" not in captured.err
    assert records == []
    assert list(tmp_path.iterdir()) == []
