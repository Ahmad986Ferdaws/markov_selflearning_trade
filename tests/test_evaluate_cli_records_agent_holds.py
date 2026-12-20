"""evaluate-cli records in the run's warnings how many agent decisions were held.

The decision-provenance counters were only printed after the report, so the
saved record (and diagnose-cli, which reads it) showed an agent row with no
caveat, and cache-only or unparseable holds raised no warning even on stdout:
a --cache-only run on an empty cache held every decision, exited 0 and saved a
flat agent row. Held decisions are now appended to the report's own warnings.
_build_policies is replaced by one returning a scripted agent (always long, a
stub cache, a real AgentStats); the run is the committed BTC snapshot and the
record is written under tmp_path, never results/.
"""

from __future__ import annotations

import json

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.agent_policy import AgentStats
from app.services.data_cache import save_run_record
from app.services.evaluation import DEFAULT_POLICIES


class StubCache:
    misses = 0
    hits = 0

    def save(self) -> None:
        pass


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


def _run(monkeypatch, tmp_path, capsys, stats: AgentStats | None):
    """Run evaluate-cli, with a scripted agent when stats is given.

    Returns (stdout, the saved record's warnings)."""
    def agent(ctx):
        return 1.0

    agent.cache = StubCache()
    agent.stats = stats

    def scripted_build_policies(settings, cache_only=False, **kwargs):
        if stats is None:
            return dict(DEFAULT_POLICIES), None
        return {**DEFAULT_POLICIES, "agent": agent}, agent

    monkeypatch.setattr(evaluate_cli, "_build_policies", scripted_build_policies)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record",
                        lambda report: save_run_record(report, tmp_path))
    evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])
    [record] = list(tmp_path.glob("BTC-USD_*.json"))
    return capsys.readouterr().out, json.loads(record.read_text())["warnings"]


def test_held_decisions_are_a_warning_in_the_report_and_in_the_saved_record(
        monkeypatch, tmp_path, capsys):
    stats = AgentStats(strict_json=10, cache_only_holds=30)
    assert stats.decisions == 40
    out, saved_warnings = _run(monkeypatch, tmp_path, capsys, stats)

    text = ("Agent row: 30 of 40 decisions held the prior position instead of using a model "
            "reply (unparseable 0, error 0, budget 0, cache-only 30); "
            "treat the agent row accordingly.")
    assert text in saved_warnings
    # printed with the report's other warnings, before the agent summary
    assert out.index("WARNINGS") < out.index(f"  - {text}") < out.index("[agent] unique model calls")


def test_every_kind_of_hold_is_counted_and_named(monkeypatch, tmp_path, capsys):
    stats = AgentStats(strict_json=12, salvaged_labeled=1, salvaged_single_number=2,
                       unparseable_hold=3, errors=4, budget_holds=5, cache_only_holds=13)
    assert stats.decisions == 40
    out, saved_warnings = _run(monkeypatch, tmp_path, capsys, stats)

    [warning] = [w for w in saved_warnings if w.startswith("Agent row:")]
    assert warning.startswith("Agent row: 25 of 40 decisions held the prior position")
    assert "(unparseable 3, error 4, budget 5, cache-only 13)" in warning
    # the printed [agent] warnings stay as they were
    assert out.count("[agent] WARNING") == 2


def test_a_run_whose_every_decision_used_a_reply_gains_no_warning(monkeypatch, tmp_path, capsys):
    out, saved_warnings = _run(monkeypatch, tmp_path, capsys, AgentStats(strict_json=8))
    assert "Agent row:" not in out
    assert not any("Agent row:" in w for w in saved_warnings)


def test_salvaged_replies_are_not_counted_as_held(monkeypatch, tmp_path, capsys):
    stats = AgentStats(strict_json=5, salvaged_labeled=2, salvaged_single_number=1)
    out, saved_warnings = _run(monkeypatch, tmp_path, capsys, stats)
    assert "Agent row:" not in out
    assert not any("Agent row:" in w for w in saved_warnings)


def test_a_run_without_an_agent_has_the_same_warnings_as_before(monkeypatch, tmp_path, capsys):
    out, saved_warnings = _run(monkeypatch, tmp_path, capsys, None)
    assert "Agent row:" not in out
    assert not any("Agent row:" in w for w in saved_warnings)
