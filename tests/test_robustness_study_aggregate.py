"""Pins the rules main() of scripts/robustness_study.py applies around run_one.

Four mutants passed the suite: `max` -> `min` for max_edge_vs_persist_bal (a
published aggregate), the sub-period split at `len(hist) // 3` instead of the
midpoint, an error row let into `temporal`, and the exit code ignoring a
failed asset once all four sub-periods are present.
tests/test_robustness_study_exit_code.py only fails assets and sub-periods
together, and tests/test_robustness_summary_reproduces.py checks rows.

No evaluation runs here: `run_one` is replaced by a stub returning canned rows,
`load_or_fetch` returns an 11-row frame, and `study.OUT` is pointed at
tmp_path, so nothing under results/ is read or written.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

import scripts.robustness_study as study

SUB_PERIODS = ["BTC-USD:early", "BTC-USD:late", "SPY:early", "SPY:late"]


def _row(symbol: str, edge: float = 0.0) -> dict:
    """A summary row carrying every key main() prints or aggregates."""
    return {
        "symbol": symbol, "n_test": 100, "model_bal": 0.5 + edge, "persist_bal": 0.5,
        "edge_vs_persist_bal": edge, "baseline_return": 0.1, "buyhold_return": 0.2,
        "beats_persistence": False, "beats_buyhold": False, "any_policy_positive": True,
    }


def _error_row(symbol: str) -> dict:
    return {"symbol": symbol, "error": "boom", "trace": "Traceback"}


def _history() -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=11, freq="D")
    return pd.DataFrame({"Close": [100.0 + i for i in range(11)]}, index=idx)


def _run(monkeypatch, tmp_path, symbols: list[str], rows: dict[str, dict]):
    """Run main() with run_one stubbed; returns (exit code, summary, histories seen)."""
    out = tmp_path / "robustness"
    history = _history()
    seen: dict[str, pd.DataFrame | None] = {}

    def fake_run_one(symbol, history=None, **kwargs):
        seen[symbol] = history
        return rows.get(symbol, _row(symbol))

    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "SYMBOLS", symbols)
    monkeypatch.setattr(study, "load_or_fetch", lambda symbol, **kwargs: (history, None))
    monkeypatch.setattr(study, "run_one", fake_run_one)
    rc = study.main()
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    return rc, summary, seen


def test_aggregate_takes_the_largest_edge_and_the_mean_over_the_assets(tmp_path, monkeypatch):
    rows = {"AAA": _row("AAA", -0.03), "BBB": _row("BBB", 0.01), "CCC": _row("CCC", -0.01)}
    rc, summary, _ = _run(monkeypatch, tmp_path, ["AAA", "BBB", "CCC"], rows)
    assert rc == 0
    agg = summary["aggregate"]
    assert agg["n_assets"] == 3 and agg["n_failed"] == 0
    assert agg["max_edge_vs_persist_bal"] == 0.01          # the largest, not the smallest
    assert agg["mean_edge_vs_persist_bal"] == pytest.approx(-0.01)
    assert [row["symbol"] for row in summary["temporal"]] == SUB_PERIODS


def test_sub_periods_are_the_two_halves_of_the_history_split_at_the_midpoint(tmp_path, monkeypatch):
    _, _, seen = _run(monkeypatch, tmp_path, ["AAA"], {})
    history = _history()
    assert seen["AAA"] is None                             # an asset run loads its own history
    for symbol in ("BTC-USD", "SPY"):
        pd.testing.assert_frame_equal(seen[f"{symbol}:early"], history.iloc[:5])
        pd.testing.assert_frame_equal(seen[f"{symbol}:late"], history.iloc[5:])
        assert len(seen[f"{symbol}:early"]) == 5 and len(seen[f"{symbol}:late"]) == 6


def test_a_sub_period_error_row_is_left_out_of_temporal_and_main_returns_one(
        tmp_path, monkeypatch, capsys):
    rows = {"SPY:late": _error_row("SPY:late")}
    rc, summary, _ = _run(monkeypatch, tmp_path, ["AAA"], rows)
    assert rc == 1
    assert [row["symbol"] for row in summary["temporal"]] == SUB_PERIODS[:3]
    assert all("error" not in row for row in summary["temporal"])
    assert summary["aggregate"]["n_failed"] == 0           # no asset failed
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "[FAILED] 1 run(s) produced no row: SPY:late"


def test_one_failed_asset_returns_one_even_with_all_four_sub_periods_present(
        tmp_path, monkeypatch, capsys):
    rows = {"BBB": _error_row("BBB")}
    rc, summary, _ = _run(monkeypatch, tmp_path, ["AAA", "BBB", "CCC"], rows)
    assert rc == 1
    assert [row["symbol"] for row in summary["temporal"]] == SUB_PERIODS
    assert summary["aggregate"]["n_assets"] == 2 and summary["aggregate"]["n_failed"] == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "[FAILED] 1 run(s) produced no row: BBB"
