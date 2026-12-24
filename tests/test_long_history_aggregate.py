"""Pins the three counting rules in long_history_study's aggregate.

These are the aggregates behind the 20-year claim. Three mutants passed the
suite: a negative hit-rate edge no longer counted as non-zero (`abs` dropped),
max_abs_edge_bal taken as the largest signed edge, and a baseline that only
TIES buy-and-hold counted as beating it (`>` -> `>=`).
tests/test_long_history_summary_reproduces.py checks the committed rows, where
none of the three rules is exercised.

No evaluation runs here: `run_one` is replaced by a stub returning canned rows
and `study.OUT` is pointed at tmp_path, so nothing under results/ is touched.
"""

from __future__ import annotations

import json

import scripts.long_history_study as study


def _row(symbol: str, edge_hit: float, edge_bal: float, baseline: float, hold: float,
         n_predictions: int, divergences: int) -> dict:
    """A summary row carrying every key main() prints or aggregates."""
    return {
        "symbol": symbol, "span": "2004-01-01 -> 2024-01-01", "n_test": n_predictions,
        "edge_vs_persist_hit": edge_hit, "edge_vs_persist_bal": edge_bal,
        "identity_check": {"n_predictions": n_predictions, "divergences": divergences},
        "baseline_return": baseline, "buyhold_return": hold,
    }


ROWS = {
    "AAA": _row("AAA", -0.004, -0.03, 0.10, 0.10, 100, 0),   # negative edges; a TIE with hold
    "BBB": _row("BBB", 0.0, 0.01, 0.20, 0.10, 50, 2),        # the only strict win over hold
    "CCC": _row("CCC", 0.002, 0.0, -0.5, 0.0, 100, 0),
}


def test_aggregate_counts_edges_by_magnitude_and_only_strict_wins_over_hold(
        tmp_path, monkeypatch, capsys):
    out = tmp_path / "long_history"
    calls = []

    def fake_run_one(symbol, years, **kwargs):
        calls.append((symbol, years))
        return ROWS[symbol]

    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "SYMBOLS", [("AAA", 20), ("BBB", 20), ("CCC", 20)])
    monkeypatch.setattr(study, "run_one", fake_run_one)

    assert study.main() == 0

    assert calls == [("AAA", 20), ("BBB", 20), ("CCC", 20)]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"] == {
        "n_assets": 3,
        "n_failed": 0,
        "assets_with_nonzero_hit_edge": 2,     # -0.004 counts, 0.0 does not
        "total_predictions": 250,
        "total_divergences": 2,
        "max_abs_edge_bal": 0.03,              # |-0.03|, not the signed maximum 0.01
        "assets_baseline_beats_hold": 1,       # 0.10 against 0.10 is not a win
    }
    assert [row["symbol"] for row in summary["assets"]] == ["AAA", "BBB", "CCC"]
    assert "[FAILED]" not in capsys.readouterr().out
