"""The agent summary evaluate-cli prints after a run (app/cli/evaluate.py::main).

When an agent policy took part, the CLI saves its response cache and prints the
decision-provenance histogram plus two warnings that tell the reader to distrust
the agent row (call budget exhausted; calls failed). None of that output had a
test. Here _build_policies is replaced by one returning a scripted agent (always
long, with a stub cache and a real AgentStats), and the run is the committed
BTC snapshot with the record written under tmp_path, never results/.
"""

from __future__ import annotations

import json

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.agent_policy import AgentStats
from app.services.data_cache import save_run_record
from app.services.evaluation import DEFAULT_POLICIES

BUDGET_WARNING = "[agent] WARNING: the unique-call budget was exhausted mid-run"
ERRORS_WARNING = "[agent] WARNING: some calls failed mid-run and held the prior position"


class StubCache:
    def __init__(self, misses: int, hits: int):
        self.misses = misses
        self.hits = hits
        self.saves = 0

    def save(self) -> None:
        self.saves += 1


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


def _run_with_agent(monkeypatch, tmp_path, capsys, stats: AgentStats, misses: int = 3, hits: int = 5):
    """Run evaluate-cli with a scripted agent; return (agent, stdout)."""
    def agent(ctx):
        return 1.0

    agent.cache = StubCache(misses, hits)
    agent.stats = stats

    def scripted_build_policies(settings, cache_only=False):
        return {**DEFAULT_POLICIES, "agent": agent}, agent

    monkeypatch.setattr(evaluate_cli, "_build_policies", scripted_build_policies)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record", lambda report: save_run_record(report, tmp_path))
    evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])
    return agent, capsys.readouterr().out


def test_summary_reports_the_cache_counts_and_every_provenance_counter(monkeypatch, tmp_path, capsys):
    stats = AgentStats(errors=4, strict_json=12, salvaged_labeled=1, salvaged_single_number=2,
                       unparseable_hold=3, budget_holds=5, cache_only_holds=13)
    assert stats.decisions == 40
    agent, out = _run_with_agent(monkeypatch, tmp_path, capsys, stats, misses=3, hits=5)

    assert agent.cache.saves == 1
    lines = out.splitlines()
    assert "[agent] unique model calls: 3  cache hits: 5  errors: 4" in lines
    assert ("[agent] decision quality (40 decisions): strict-JSON 12  salvaged-labeled 1  "
            "salvaged-number 2  held(unparseable) 3  held(error) 4  held(budget) 5  "
            "held(cache-only) 13   [30% clean]") in lines          # 12 / 40
    assert BUDGET_WARNING in out and ERRORS_WARNING in out
    # printed after the report and before the record line
    assert (out.index("=== Daily Evaluation: BTC-USD ===")
            < out.index("[agent] unique model calls")
            < out.index("[record] saved ->"))


def test_the_report_and_the_record_gain_an_agent_row(monkeypatch, tmp_path, capsys):
    _, out = _run_with_agent(monkeypatch, tmp_path, capsys, AgentStats(strict_json=8))
    rows = {line.split()[0]: line.split() for line in out.splitlines()
            if line.startswith("  ") and line.split() and line.split()[0] in {"baseline", "buy_hold", "agent"}}
    assert set(rows) == {"baseline", "buy_hold", "agent"}
    assert rows["agent"][1:] == rows["buy_hold"][1:]        # always long == buy & hold, same engine
    records = list(tmp_path.glob("BTC-USD_*.json"))
    assert len(records) == 1                                # written under tmp_path, not results/
    assert f"[record] saved -> {records[0]}" in out
    names = [p["name"] for p in json.loads(records[0].read_text())["policies"]]
    assert names == ["baseline", "buy_hold", "agent"]


def test_a_fully_clean_run_reads_100_percent_and_prints_no_warning(monkeypatch, tmp_path, capsys):
    _, out = _run_with_agent(monkeypatch, tmp_path, capsys, AgentStats(strict_json=8), misses=2, hits=6)
    assert "[agent] unique model calls: 2  cache hits: 6  errors: 0" in out
    assert "[agent] decision quality (8 decisions): strict-JSON 8  " in out
    assert "[100% clean]" in out
    assert "[agent] WARNING" not in out


@pytest.mark.parametrize("budget_holds, errors", [(0, 0), (2, 0), (0, 3), (2, 3)])
def test_each_warning_appears_only_for_its_own_counter(monkeypatch, tmp_path, capsys, budget_holds, errors):
    stats = AgentStats(strict_json=10, budget_holds=budget_holds, errors=errors)
    _, out = _run_with_agent(monkeypatch, tmp_path, capsys, stats)
    assert (BUDGET_WARNING in out) == (budget_holds > 0)
    assert (ERRORS_WARNING in out) == (errors > 0)
    assert out.count("[agent] WARNING") == (budget_holds > 0) + (errors > 0)


def test_zero_decisions_prints_no_quality_line_and_does_not_divide_by_zero(monkeypatch, tmp_path, capsys):
    stats = AgentStats()
    assert stats.decisions == 0
    agent, out = _run_with_agent(monkeypatch, tmp_path, capsys, stats, misses=0, hits=0)
    assert agent.cache.saves == 1
    assert "[agent] unique model calls: 0  cache hits: 0  errors: 0" in out
    assert "decision quality" not in out
    assert "[agent] WARNING" not in out
    assert "[record] saved ->" in out
