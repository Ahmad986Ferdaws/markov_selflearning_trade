"""docs/16 section 4 splits the 20 assets by the sign of buy-and-hold and says
how the baseline did on each side. The committed record is the evidence for
that sentence, so the split is recomputed from results/robustness/summary.json
here: 11 assets with hold < 0, of which the baseline beat hold in 10; 9 with
hold >= 0, where it never won: it lost in 8 and tied in 1. The tie is NVDA,
where the baseline made one trade (the entry) and its return equals
buy-and-hold to the last digit. The doc used to say "it lost" for all 9.

The record is only read; nothing under results/ is changed.
"""

from __future__ import annotations

import json
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
ASSETS = json.loads(
    (ROOT / "results" / "robustness" / "summary.json").read_text(encoding="utf-8")
)["assets"]
DOC = (ROOT / "docs" / "16-robustness-study.md").read_text(encoding="utf-8")


def _hold_negative() -> list[dict]:
    return [row for row in ASSETS if row["buyhold_return"] < 0]


def _hold_non_negative() -> list[dict]:
    return [row for row in ASSETS if row["buyhold_return"] >= 0]


def test_the_record_splits_into_eleven_and_nine_assets():
    assert len(ASSETS) == 20
    assert (len(_hold_negative()), len(_hold_non_negative())) == (11, 9)


def test_where_hold_lost_money_the_baseline_beat_it_in_exactly_ten_of_eleven():
    winners = [row for row in _hold_negative() if row["baseline_return"] > row["buyhold_return"]]
    assert len(winners) == 10
    assert all(row["beats_buyhold"] for row in winners)


def test_where_hold_did_not_lose_the_baseline_lost_in_eight_and_tied_in_one():
    rows = _hold_non_negative()
    below = [row for row in rows if row["baseline_return"] < row["buyhold_return"]]
    equal = [row for row in rows if row["baseline_return"] == row["buyhold_return"]]
    above = [row for row in rows if row["baseline_return"] > row["buyhold_return"]]
    assert (len(below), len(equal), len(above)) == (8, 1, 0)
    assert not any(row["beats_buyhold"] for row in rows)


def test_the_tie_is_nvda_with_a_single_trade():
    (tie,) = [row for row in ASSETS if row["baseline_return"] == row["buyhold_return"]]
    assert tie["symbol"] == "NVDA"
    assert tie["baseline_trades"] == 1          # one entry, no exit: the same path as holding
    assert tie["beats_buyhold"] is False


def test_docs16_states_the_split_the_record_shows():
    assert "lost in 8" in DOC
    assert "tied in 1" in DOC
