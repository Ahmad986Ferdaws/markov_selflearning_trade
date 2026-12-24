"""Pins the counting rules in logic_depth_study's aggregate.

Three mutants passed the suite: worst_m2_edge / best_m2_edge taken over every
run instead of only the runs whose memory-2 model attempted a switch (a
non-firing run's edge is definitionally 0 and would dilute the range), and
runs_prefix_dominant_throughout counting a self-probability of exactly 0.5.
tests/test_logic_depth_summary_claims.py and
tests/test_study_mains_rebuild_summaries.py compare against the committed
summary, where no value sits on these edges.

No analysis runs here: `_configs` returns four fake configs, `analyze` is
replaced by a stub returning canned run dicts and `study.OUT` is pointed at
tmp_path, so nothing under results/ is read or written.
"""

from __future__ import annotations

import json

import pytest

import scripts.logic_depth_study as study

NAMES = ("AAA", "BBB", "CCC", "DDD")


def _run_row(symbol: str, attempts: int, edge: float | None, *, min_self: float = 0.9,
             n_scored: int = 100, divergences: int = 0) -> dict:
    """A run dict carrying every key main() prints or aggregates."""
    return {
        "symbol": symbol, "n_scored": n_scored, "divergences": divergences,
        "min_prefix_self_prob": min_self,
        "ll_improvement": 0.01, "ll_improvement_vs_sticky2": 0.01,
        "brier_improvement": 0.001, "brier_improvement_vs_sticky2": 0.001,
        "m2": {"scored": 50 if edge is not None else 0, "attempts": attempts,
               "switchy_contexts": 1 if attempts else 0, "edge": edge},
    }


def _aggregate(monkeypatch, tmp_path, rows: list[dict]) -> dict:
    """Run main() over the canned rows and return the aggregate it wrote."""
    out = tmp_path / "logic_depth"
    by_symbol = {row["symbol"]: row for row in rows}

    def fake_analyze(symbol, years, window, k, **kwargs):
        return by_symbol[symbol]

    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "_configs",
                        lambda **kwargs: [(row["symbol"], 3, 20, 0.35, "hash") for row in rows])
    monkeypatch.setattr(study, "analyze", fake_analyze)
    assert study.main() is None
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [run["symbol"] for run in summary["runs"]] == [row["symbol"] for row in rows]
    return summary["aggregate"]


def test_m2_edge_range_is_taken_only_over_runs_that_attempted_a_switch(tmp_path, monkeypatch):
    rows = [_run_row("AAA", 0, 0.0), _run_row("BBB", 3, 0.2),
            _run_row("CCC", 2, 0.05), _run_row("DDD", 0, None)]
    agg = _aggregate(monkeypatch, tmp_path, rows)
    # AAA never fired: its definitional 0.0 must not become the worst edge
    assert (agg["worst_m2_edge"], agg["best_m2_edge"]) == (0.05, 0.2)
    assert agg["total_m2_attempts"] == 5


def test_a_single_firing_run_with_a_negative_edge_is_both_ends_of_the_range(tmp_path, monkeypatch):
    rows = [_run_row("AAA", 0, 0.0), _run_row("BBB", 4, -0.3),
            _run_row("CCC", 0, 0.0), _run_row("DDD", 0, None)]
    agg = _aggregate(monkeypatch, tmp_path, rows)
    # without the filter the non-firing 0.0 would be reported as the best edge
    assert (agg["worst_m2_edge"], agg["best_m2_edge"]) == (-0.3, -0.3)


def test_no_firing_run_leaves_both_ends_of_the_range_empty(tmp_path, monkeypatch):
    rows = [_run_row(name, 0, edge) for name, edge in zip(NAMES, (0.0, 0.0, None, 0.0))]
    agg = _aggregate(monkeypatch, tmp_path, rows)
    assert (agg["worst_m2_edge"], agg["best_m2_edge"]) == (None, None)
    assert agg["total_m2_attempts"] == 0


def test_prefix_dominance_needs_a_self_probability_strictly_above_one_half(tmp_path, monkeypatch):
    rows = [_run_row(name, 0, 0.0, min_self=p) for name, p in zip(NAMES, (0.5, 0.6, 0.7, 0.8))]
    agg = _aggregate(monkeypatch, tmp_path, rows)
    assert agg["runs_prefix_dominant_throughout"] == 3      # exactly 0.5 is not dominant
    assert agg["global_min_prefix_self_prob"] == 0.5


def test_the_upper_bound_is_reported_only_while_no_run_diverged(tmp_path, monkeypatch):
    clean = [_run_row(name, 0, 0.0, n_scored=n) for name, n in zip(NAMES, (100, 200, 300, 400))]
    agg = _aggregate(monkeypatch, tmp_path, clean)
    assert agg["pooled_predictions"] == 1000 and agg["pooled_divergences"] == 0
    assert agg["divergence_rate_95pct_upper_bound"] == pytest.approx(1 - 0.05 ** (1 / 1000))

    diverged = [*clean[:3], _run_row("DDD", 0, 0.0, n_scored=400, divergences=1)]
    agg = _aggregate(monkeypatch, tmp_path, diverged)
    assert agg["pooled_predictions"] == 1000 and agg["pooled_divergences"] == 1
    assert agg["divergence_rate_95pct_upper_bound"] is None
