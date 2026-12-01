"""Every row of the two logic-study records must still come out of the code.

results/model_logic/summary.json and results/logic_depth/summary.json carry
the hazard, duration-model, log-loss and Brier numbers docs/19 quotes, but
`model_logic_study.analyze` was never called by a test and
`logic_depth_study.analyze` only on synthetic data. Here both are run on all
28 configurations `_configs()` reads from the committed run records, against
the pinned snapshots, and each result must equal the committed row after a
JSON round trip, with no key excluded.

Read-only: neither `main` (the functions that write the two records) is
called. `analyze` resolves data/snapshots relative to the current directory,
so every test runs from the repository root, and `fetch_daily_history` is
replaced by a function that raises: a missing snapshot is a failure here,
never a download.
"""

from __future__ import annotations

import contextlib
import functools
import json
from pathlib import Path

import pytest

import app
import scripts.logic_depth_study as logic_depth
import scripts.model_logic_study as model_logic

ROOT = Path(app.__file__).resolve().parent.parent
MODEL_LOGIC_RUNS = json.loads(
    (ROOT / "results" / "model_logic" / "summary.json").read_text(encoding="utf-8")
)["runs"]
LOGIC_DEPTH_RUNS = json.loads(
    (ROOT / "results" / "logic_depth" / "summary.json").read_text(encoding="utf-8")
)["runs"]
N_RUNS = 28
IDS = [f"{run['symbol']}-{run['years']}y" for run in MODEL_LOGIC_RUNS]


@pytest.fixture(autouse=True)
def _at_repo_root_without_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("fetch_daily_history reached: a pinned snapshot is missing")

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", refuse)


@pytest.fixture(scope="module")
def cfgs() -> list[tuple[str, int, int, float, str]]:
    with contextlib.chdir(ROOT):               # _configs() globs results/ relative to the cwd
        return model_logic._configs()


@functools.lru_cache(maxsize=None)
def _fresh(study_name: str, cfg: tuple[str, int, int, float, str]) -> dict:
    """analyze() for one configuration, as it would look once saved to JSON."""
    study = {"model_logic": model_logic, "logic_depth": logic_depth}[study_name]
    return json.loads(json.dumps(study.analyze(*cfg[:4], expected_hash=cfg[4])))


def test_the_configs_line_up_with_both_records_row_for_row(cfgs):
    assert len(cfgs) == len(MODEL_LOGIC_RUNS) == len(LOGIC_DEPTH_RUNS) == N_RUNS
    for cfg, logic_row, depth_row in zip(cfgs, MODEL_LOGIC_RUNS, LOGIC_DEPTH_RUNS):
        expected = {"symbol": cfg[0], "years": cfg[1], "window": cfg[2], "k": cfg[3]}
        assert {key: logic_row[key] for key in expected} == expected
        assert {key: depth_row[key] for key in expected} == expected


@pytest.mark.parametrize("i", range(N_RUNS), ids=IDS)
def test_model_logic_row_is_reproduced_from_the_pinned_data(cfgs, i):
    assert _fresh("model_logic", cfgs[i]) == MODEL_LOGIC_RUNS[i]


@pytest.mark.parametrize("i", range(N_RUNS), ids=IDS)
def test_logic_depth_row_is_reproduced_from_the_pinned_data(cfgs, i):
    assert _fresh("logic_depth", cfgs[i]) == LOGIC_DEPTH_RUNS[i]


def test_logic_depth_rows_pool_to_16773_predictions_and_no_divergence(cfgs):
    rows = [_fresh("logic_depth", cfg) for cfg in cfgs]
    assert sum(row["n_scored"] for row in rows) == 16773
    assert sum(row["divergences"] for row in rows) == 0


def test_the_duration_model_fires_23_times_on_5_runs(cfgs):
    attempts = [_fresh("model_logic", cfg)["duration_model"]["attempts"] for cfg in cfgs]
    assert sum(attempts) == 23
    assert sum(1 for n in attempts if n > 0) == 5
