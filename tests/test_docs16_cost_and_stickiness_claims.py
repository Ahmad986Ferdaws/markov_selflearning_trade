"""docs/16 states the cost per trade and the sideways stickiness the records hold.

Section 4 said the baseline "pays 0.8% round-trip on every regime flip". The engine
charges fee + slippage = 0.8% on every fill, so a full exit and re-entry costs 1.6%:
in every robustness record the baseline's total cost is its trade count times 0.008.
Section 3 said the sideways regime has "self-transition near 0.98" across assets;
over the twenty 3-year runs in results/model_logic/summary.json the sideways diagonal
runs from 0.73 (AMZN) to 0.98 (NVDA).

The records are only read; nothing under results/ is changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app
from app.services.regime import STATE_ORDER

ROOT = Path(app.__file__).resolve().parent.parent
ROBUSTNESS = ROOT / "results" / "robustness"
ASSETS = json.loads((ROBUSTNESS / "summary.json").read_text(encoding="utf-8"))["assets"]
RUNS = json.loads((ROOT / "results" / "model_logic" / "summary.json").read_text(encoding="utf-8"))["runs"]
DOC = (ROOT / "docs" / "16-robustness-study.md").read_text(encoding="utf-8")

COST_PER_FILL = 0.008  # fee 0.3% + slippage 0.5%, the study's settings


def _asset_records() -> list[dict]:
    """The 20 per-asset robustness reports (the four ':early' / ':late' halves excluded)."""
    paths = [p for p in sorted(ROBUSTNESS.glob("*.json")) if p.name != "summary.json" and ":" not in p.name]
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def _baseline(record: dict) -> dict:
    rows = [policy for policy in record["policies"] if policy["name"] == "baseline"]
    assert len(rows) == 1, f"{record['symbol']}: expected one baseline policy"
    return rows[0]


def _three_year_sideways_diagonals() -> dict[str, float]:
    side = STATE_ORDER.index("sideways")
    return {run["symbol"]: run["matrix_diag"][side] for run in RUNS if run["years"] == 3}


def test_the_twenty_asset_records_are_the_twenty_summary_assets():
    assert sorted(record["symbol"] for record in _asset_records()) == sorted(row["symbol"] for row in ASSETS)
    assert len(ASSETS) == 20


def test_the_baseline_pays_the_cost_rate_once_per_fill_in_every_record():
    for record in _asset_records():
        baseline = _baseline(record)
        assert baseline["total_cost"] == pytest.approx(baseline["num_trades"] * COST_PER_FILL, abs=1e-9), (
            record["symbol"]
        )


def test_the_records_include_a_baseline_that_traded_more_than_once():
    """Otherwise the per-fill equality above would say nothing about exits and re-entries."""
    assert max(_baseline(record)["num_trades"] for record in _asset_records()) >= 2


def test_sideways_is_the_third_matrix_diagonal_entry():
    assert STATE_ORDER.index("sideways") == 2


def test_the_sideways_self_transition_runs_from_amzn_to_nvda():
    diagonals = _three_year_sideways_diagonals()
    assert len(diagonals) == 20
    lowest, highest = min(diagonals, key=diagonals.get), max(diagonals, key=diagonals.get)
    assert (lowest, round(diagonals[lowest], 2)) == ("AMZN", 0.73)
    assert (highest, round(diagonals[highest], 2)) == ("NVDA", 0.98)


def test_docs16_states_the_cost_per_fill_and_not_a_round_trip():
    assert "0.8% round-trip" not in DOC
    assert "pays 0.8% on every fill, so 1.6% for a full exit and re-entry" in DOC


def test_docs16_states_the_range_of_the_sideways_self_transition():
    assert "self-transition near 0.98" not in DOC
    assert "with a sideways self-transition between 0.73 (AMZN) and 0.98 (NVDA)" in DOC
