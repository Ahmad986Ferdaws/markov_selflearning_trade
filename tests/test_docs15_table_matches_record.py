"""docs/15's two result tables say what the committed headline record says.

docs/15-phase-a-results.md prints the Phase A numbers by hand. Its buy-and-hold
row once read -47.8% / -1.18 while results/BTC-USD_4a150b23.json (and README,
docs/16 and the site) say -47.7% / -1.17: the doc had been mis-rounded. These
format the record the way the doc formats it (percentages to one decimal with a
U+2212 minus, Sharpe to two decimals, log-loss to three) and compare cell by
cell, so the doc cannot drift from the record again. Only JSON and Markdown are
read; no engine code runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
DOC = ROOT / "docs" / "15-phase-a-results.md"
HEADLINE = ROOT / "results" / "BTC-USD_4a150b23.json"

MINUS = "−"
POLICY_ROWS = {"baseline (regime)": "baseline", "buy & hold": "buy_hold"}   # doc label -> record name


def _record() -> dict:
    return json.loads(HEADLINE.read_text(encoding="utf-8"))


def _row(label: str) -> list[str]:
    """The cells after the label of the single table row that starts with ``label``."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in DOC.read_text(encoding="utf-8").splitlines()
        if line.startswith("|")
    ]
    found = [row[1:] for row in rows if row[0].replace("*", "").strip() == label]
    assert len(found) == 1, f"expected exactly one {label!r} row in docs/15, found {len(found)}"
    return [cell.replace("*", "") for cell in found[0]]


def _signed(value: float, spec: str, suffix: str = "") -> str:
    """``value`` formatted with ``spec``, with a typographic minus when negative."""
    return (MINUS if value < 0 else "") + format(abs(value), spec) + suffix


def _pct(value: float) -> str:
    return _signed(value * 100, ".1f", "%")


@pytest.mark.parametrize("label, name", sorted(POLICY_ROWS.items()))
def test_policy_row_equals_the_record_formatted_as_the_doc_formats_it(label, name):
    policy = next(p for p in _record()["policies"] if p["name"] == name)
    expected = [
        _pct(policy["total_return"]),
        _signed(policy["sharpe"], ".2f"),
        _pct(policy["max_drawdown"]),
        str(policy["num_trades"]),
        _pct(policy["total_cost"]),
    ]
    assert _row(label) == expected


def test_the_markov_row_of_the_accuracy_table_matches_the_record():
    acc = _record()["accuracy"]
    assert _row("Markov model") == [_pct(acc["hit_rate"]), _pct(acc["balanced_accuracy"]), f"{acc['log_loss']:.3f}"]


def test_the_naive_row_of_the_accuracy_table_matches_the_record():
    acc = _record()["accuracy"]
    expected = [_pct(acc["naive_hit_rate"]), _pct(acc["naive_balanced"]), f"{acc['naive_log_loss']:.3f}"]
    assert _row("Naive (majority)") == expected


def test_the_persistence_row_of_the_accuracy_table_matches_the_record():
    acc = _record()["accuracy"]
    row = _row('Persistence ("tomorrow = today")')
    assert row[:2] == [_pct(acc["persistence_hit_rate"]), _pct(acc["persistence_balanced"])]

