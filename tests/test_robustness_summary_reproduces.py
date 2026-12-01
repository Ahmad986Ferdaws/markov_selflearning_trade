"""The 20-asset table must still come out of the engine, not only out of a file.

tests/test_committed_results_records.py pins results/robustness/summary.json
by reading the JSON back ("No engine code runs"), so nothing proved that
today's engine still produces those rows, and `robustness_study._summarize`
had no test at all. Here every committed row (20 assets, plus the BTC and SPY
early/late halves) is re-derived from its pinned snapshot with the study's own
protocol and compared key by key after a JSON round trip. Every key must be
exactly equal except `warnings`, where the committed warnings must all still
be emitted: honesty gates only append, and the engine has added one since the
record was written.

Read-only: `run_one` and `main` (the functions that write under results/) are
never called, and `fetch_daily_history` is replaced by a function that raises,
so a missing snapshot is a failure here, never a download.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app
import scripts.robustness_study as study
from app.services.data_cache import load_or_fetch
from app.services.evaluation import evaluate

ROOT = Path(app.__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "data" / "snapshots"
RECORD = json.loads((ROOT / "results" / "robustness" / "summary.json").read_text(encoding="utf-8"))
ASSET_ROWS = RECORD["assets"]
TEMPORAL_ROWS = RECORD["temporal"]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fetch_daily_history reached: a pinned 3-year snapshot is missing")

    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", refuse)


def _history(symbol: str):
    history, source = load_or_fetch(symbol, years=3, cache_dir=SNAPSHOTS)
    assert source.startswith("cache:")
    return history


def _fresh_row(symbol: str, history) -> dict:
    """What the study would write for this history today, as it would look once
    saved: `_summarize` of the same `evaluate(...)` call `run_one` makes."""
    report = evaluate(
        history, symbol=symbol, train_frac=0.7,
        grid_windows=study.GRID_WINDOWS, grid_k=study.GRID_K,
        fee_pct=0.3, slippage_pct=0.5,
    )
    return json.loads(json.dumps(study._summarize(symbol, report)))


def _assert_reproduces(fresh: dict, committed: dict) -> None:
    assert set(fresh) == set(committed)
    differing = {
        key: (fresh[key], committed[key])
        for key in committed
        if key != "warnings" and fresh[key] != committed[key]
    }
    assert differing == {}, f"{committed['symbol']}: (fresh, committed) differ: {differing}"
    dropped = [w for w in committed["warnings"] if w not in fresh["warnings"]]
    assert dropped == [], f"{committed['symbol']}: committed warnings no longer emitted: {dropped}"


def test_the_record_holds_the_twenty_assets_and_four_sub_periods_the_study_runs():
    assert [row["symbol"] for row in ASSET_ROWS] == study.SYMBOLS
    assert [row["symbol"] for row in TEMPORAL_ROWS] == [
        "BTC-USD:early", "BTC-USD:late", "SPY:early", "SPY:late",
    ]
    assert all("error" not in row for row in ASSET_ROWS + TEMPORAL_ROWS)


@pytest.mark.parametrize("committed", ASSET_ROWS, ids=[row["symbol"] for row in ASSET_ROWS])
def test_asset_row_is_reproduced_from_its_pinned_snapshot(committed):
    symbol = committed["symbol"]
    _assert_reproduces(_fresh_row(symbol, _history(symbol)), committed)


@pytest.mark.parametrize("committed", TEMPORAL_ROWS, ids=[row["symbol"] for row in TEMPORAL_ROWS])
def test_sub_period_row_is_reproduced_from_half_of_its_pinned_snapshot(committed):
    symbol, _, label = committed["symbol"].partition(":")
    history = _history(symbol)
    mid = len(history) // 2                    # the split the study makes
    half = {"early": history.iloc[:mid], "late": history.iloc[mid:]}[label]
    _assert_reproduces(_fresh_row(committed["symbol"], half), committed)
