"""Each study's main() must rebuild its committed summary.json byte for byte.

The aggregate blocks at the end of the four study mains produce the numbers
README and docs/16, 18 and 19 quote (the pooled divergence bound, the best and
worst edges, the counts of assets that beat persistence or buy-and-hold), yet
no test ran them under an assertion: the existing tests read the JSON back or
re-derive single rows. A dropped row, a reversed comparison or min swapped for
max in an aggregate would have passed.

Here every main() runs with its expensive step canned: `analyze` / `run_one`
return the committed rows, so only the loop, the aggregate and the write are
exercised, and the file main() writes must equal the committed file as text.

Never writes under results/: every study's OUT is pointed at a directory two
levels below tmp_path that does not exist yet, which also checks that main()
creates it. robustness_study.main() reads the pinned BTC-USD and SPY 3-year
snapshots to cut the halves; `fetch_daily_history` is replaced by a function
that raises, so a missing snapshot is a failure here, never a download.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app
import scripts.logic_depth_study as logic_depth
import scripts.long_history_study as long_history
import scripts.model_logic_study as model_logic
import scripts.robustness_study as robustness

ROOT = Path(app.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _at_repo_root_without_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fetch_daily_history reached: a pinned snapshot is missing")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", refuse)


def _committed_text(study_dir: str) -> str:
    return (ROOT / "results" / study_dir / "summary.json").read_text(encoding="utf-8")


def _fresh_out(tmp_path: Path, study_dir: str) -> Path:
    out = tmp_path / "new" / study_dir
    assert not out.parent.exists()
    return out


@pytest.mark.parametrize(
    ("study", "study_dir"),
    [(model_logic, "model_logic"), (logic_depth, "logic_depth")],
    ids=["model_logic", "logic_depth"],
)
def test_a_logic_study_main_rebuilds_its_summary_from_the_committed_runs(
    study, study_dir, tmp_path, monkeypatch, capsys
):
    committed = _committed_text(study_dir)
    runs = iter(json.loads(committed)["runs"])
    calls = []

    def canned_analyze(symbol, years, window, k, expected_hash=None, **kwargs):
        calls.append((symbol, years, window, k, expected_hash))
        return next(runs)

    out = _fresh_out(tmp_path, study_dir)
    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "analyze", canned_analyze)

    study.main()

    assert calls == model_logic._configs()
    assert next(runs, None) is None
    assert (out / "summary.json").read_text(encoding="utf-8") == committed
    assert [p.name for p in out.iterdir()] == ["summary.json"]
    assert f"[saved] {out / 'summary.json'}" in capsys.readouterr().out


def test_long_history_main_rebuilds_its_summary_from_the_committed_rows(
    tmp_path, monkeypatch, capsys
):
    committed = _committed_text("long_history")
    rows = {(row["symbol"], row["years_requested"]): row for row in json.loads(committed)["assets"]}
    assert len(rows) == len(long_history.SYMBOLS)

    def canned_run_one(symbol, years, **kwargs):
        return rows[(symbol, years)]

    out = _fresh_out(tmp_path, "long_history")
    monkeypatch.setattr(long_history, "OUT", out)
    monkeypatch.setattr(long_history, "run_one", canned_run_one)

    assert long_history.main() == 0

    assert (out / "summary.json").read_text(encoding="utf-8") == committed
    assert [p.name for p in out.iterdir()] == ["summary.json"]
    assert "[FAILED]" not in capsys.readouterr().out


def test_robustness_main_rebuilds_its_summary_from_the_committed_rows(
    tmp_path, monkeypatch, capsys
):
    committed = _committed_text("robustness")
    record = json.loads(committed)
    rows = {row["symbol"]: row for row in record["assets"] + record["temporal"]}
    assert len(rows) == len(robustness.SYMBOLS) + 4
    half_lengths = {}

    def canned_run_one(symbol, history=None, **kwargs):
        if history is not None:
            half_lengths[symbol] = len(history)
        return rows[symbol]

    out = _fresh_out(tmp_path, "robustness")
    monkeypatch.setattr(robustness, "OUT", out)
    monkeypatch.setattr(robustness, "run_one", canned_run_one)

    assert robustness.main() == 0

    assert (out / "summary.json").read_text(encoding="utf-8") == committed
    assert [p.name for p in out.iterdir()] == ["summary.json"]
    assert sorted(half_lengths) == ["BTC-USD:early", "BTC-USD:late", "SPY:early", "SPY:late"]
    assert all(length > 0 for length in half_lengths.values())
    assert "[FAILED]" not in capsys.readouterr().out
