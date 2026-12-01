"""The 0 / 11,348 divergence claim must still come out of the engine.

docs/18's long-history result rests on `long_history_study._count_divergences`
(how often argmax(P[today]) differs from today's state on the held-out days),
which no test called, and on rows of results/long_history/summary.json that
were only ever read back from JSON. Here each of the eight committed rows is
re-derived from its pinned long snapshot: the pointwise identity check, the
accuracy numbers of the same `evaluate(...)` call the study makes, the data
hash, and the span the row says the data covers. Committed warnings must all
still be emitted (honesty gates only append).

Read-only: `run_one` and `main` (the functions that write under results/) are
never called, and `fetch_daily_history` is replaced by a function that raises,
so a missing snapshot is a failure here, never a download.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

import app
import scripts.long_history_study as study
from app.services.data_cache import load_or_fetch
from app.services.evaluation import evaluate

ROOT = Path(app.__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "data" / "snapshots"
RECORD = json.loads((ROOT / "results" / "long_history" / "summary.json").read_text(encoding="utf-8"))
ROWS = RECORD["assets"]
IDS = [row["symbol"] for row in ROWS]
REPRODUCED_EXACTLY = (
    "n_test", "chosen_window", "chosen_k", "model_hit", "model_bal", "persist_hit", "persist_bal",
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fetch_daily_history reached: a pinned long snapshot is missing")

    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", refuse)


@functools.lru_cache(maxsize=None)
def _history(symbol: str, years: int):
    history, source = load_or_fetch(symbol, years=years, cache_dir=SNAPSHOTS)
    assert source.startswith("cache:")
    return history


@functools.lru_cache(maxsize=None)
def _identity(symbol: str, years: int, window: int, k: float) -> dict:
    return study._count_divergences(_history(symbol, years), window, k)


def test_the_record_holds_the_eight_assets_the_study_runs():
    assert [(row["symbol"], row["years_requested"]) for row in ROWS] == study.SYMBOLS
    assert all("error" not in row for row in ROWS)


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_pointwise_identity_check_is_reproduced(row):
    fresh = _identity(row["symbol"], row["years_requested"], row["chosen_window"], row["chosen_k"])
    assert fresh == row["identity_check"]
    assert fresh["n_predictions"] == row["n_test"]      # every held-out day is checked


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_evaluation_numbers_and_data_hash_are_reproduced(row):
    report = evaluate(
        _history(row["symbol"], row["years_requested"]), symbol=row["symbol"], train_frac=0.7,
        grid_windows=study.GRID_WINDOWS, grid_k=study.GRID_K,
        fee_pct=0.3, slippage_pct=0.5,
    )
    accuracy = report.accuracy
    fresh = json.loads(json.dumps({
        "n_test": accuracy.n,
        "chosen_window": report.chosen_window,
        "chosen_k": report.chosen_k,
        "model_hit": accuracy.hit_rate,
        "model_bal": accuracy.balanced_accuracy,
        "persist_hit": accuracy.persistence_hit_rate,
        "persist_bal": accuracy.persistence_balanced,
    }))
    assert fresh == {key: row[key] for key in REPRODUCED_EXACTLY}
    assert report.data_hash[:12] == row["data_hash"]
    dropped = [w for w in row["warnings"] if w not in report.warnings]
    assert dropped == [], f"{row['symbol']}: committed warnings no longer emitted: {dropped}"


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_span_and_day_count_describe_the_pinned_snapshot(row):
    history = _history(row["symbol"], row["years_requested"])
    assert f"{history.index[0].date()} -> {history.index[-1].date()}" == row["span"]
    assert len(history) == row["n_days"]


def test_the_eight_identity_checks_sum_to_11348_predictions_and_no_divergence():
    checks = [
        _identity(row["symbol"], row["years_requested"], row["chosen_window"], row["chosen_k"])
        for row in ROWS
    ]
    assert len(checks) == 8
    assert sum(check["n_predictions"] for check in checks) == 11348
    assert sum(check["divergences"] for check in checks) == 0
    assert RECORD["aggregate"]["total_predictions"] == 11348
    assert RECORD["aggregate"]["total_divergences"] == 0
