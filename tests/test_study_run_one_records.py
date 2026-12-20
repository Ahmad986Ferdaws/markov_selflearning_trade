"""run_one must still write the committed per-asset record, with the documented protocol.

The reproduce tests for the robustness and long-history studies call
`evaluate(...)` themselves with their own 0.7 / 0.3 / 0.5, so `run_one`, the
function that holds the studies' real split, costs and record write, only ever
ran on synthetic data. Its slippage could change, its record write could be
deleted, or the two grids the long-history comment calls "IDENTICAL" could
drift apart without a test failing.

Here each study's `run_one` runs once on the pinned EURUSD=X snapshot, with
OUT pointed at a directory below tmp_path that does not exist yet, and the one
file it writes is compared with the committed record: every committed key must
still be there with an equal value, recursively. Newer keys are allowed and,
for `warnings`, the committed entries must all still be present, because
gates and fields only append.

Nothing is written under results/, and `fetch_daily_history` is replaced by a
function that raises: a missing snapshot is a failure here, never a download.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app
import scripts.long_history_study as long_history
import scripts.robustness_study as robustness

ROOT = Path(app.__file__).resolve().parent.parent
SYMBOL = "EURUSD=X"
RECORD_NAME = "EURUSD_X.json"


@pytest.fixture(autouse=True)
def _at_repo_root_without_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fetch_daily_history reached: a pinned snapshot is missing")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", refuse)


def _assert_committed_is_kept(committed, fresh, where: str) -> None:
    """Every committed key and value is still in `fresh`; `fresh` may hold more keys."""
    if isinstance(committed, dict):
        assert isinstance(fresh, dict), where
        for key, value in committed.items():
            assert key in fresh, f"{where}.{key} is gone"
            if key == "warnings":
                missing = [w for w in value if w not in fresh[key]]
                assert not missing, f"{where}.warnings lost {missing}"
            else:
                _assert_committed_is_kept(value, fresh[key], f"{where}.{key}")
    elif isinstance(committed, list):
        assert isinstance(fresh, list) and len(fresh) == len(committed), where
        for i, (old, new) in enumerate(zip(committed, fresh)):
            _assert_committed_is_kept(old, new, f"{where}[{i}]")
    else:
        assert fresh == committed, where


def _run_and_compare(study, study_dir: str, tmp_path, monkeypatch, *args) -> dict:
    out = tmp_path / "new" / study_dir
    monkeypatch.setattr(study, "OUT", out)

    row = study.run_one(SYMBOL, *args)

    assert "error" not in row, row
    assert [p.name for p in out.iterdir()] == [RECORD_NAME]
    committed = json.loads((ROOT / "results" / study_dir / RECORD_NAME).read_text(encoding="utf-8"))
    fresh = json.loads((out / RECORD_NAME).read_text(encoding="utf-8"))
    _assert_committed_is_kept(committed, fresh, study_dir)
    return json.loads(json.dumps(row))


def test_robustness_run_one_writes_the_committed_eurusd_record(tmp_path, monkeypatch):
    row = _run_and_compare(robustness, "robustness", tmp_path, monkeypatch)

    assert row["symbol"] == SYMBOL


def test_long_history_run_one_writes_the_committed_eurusd_record(tmp_path, monkeypatch):
    row = _run_and_compare(long_history, "long_history", tmp_path, monkeypatch, 20)

    assert row["symbol"] == SYMBOL and row["years_requested"] == 20


def test_both_studies_search_the_same_documented_grid():
    assert long_history.GRID_WINDOWS == robustness.GRID_WINDOWS == (10, 20, 30)
    assert long_history.GRID_K == robustness.GRID_K == (0.2, 0.35, 0.5, 0.75)
