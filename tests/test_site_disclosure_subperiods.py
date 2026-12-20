"""Site disclosure 01 states the sub-period result the robustness record holds.

results/robustness/summary.json ``temporal`` has four half-window runs. Three
reproduce the model == persistence identity exactly; in the fourth (early BTC) the
model scored below persistence. The disclosure used to fold the sub-periods into
"20 markets + sub-periods (0 / 20)", which claimed they reproduced without exception.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"
SUMMARY = ROOT / "results" / "robustness" / "summary.json"

_DISCLOSURE_01 = re.compile(r'<div class="c"><div class="n">01</div><p>(.*?)</p></div>', re.DOTALL)


def _disclosure() -> str:
    found = _DISCLOSURE_01.findall(INDEX.read_text(encoding="utf-8"))
    assert len(found) == 1, f"expected exactly one disclosure 01, found {len(found)}"
    return found[0]


def _temporal() -> list[dict]:
    return json.loads(SUMMARY.read_text(encoding="utf-8"))["temporal"]


def test_the_disclosure_counts_the_sub_periods_that_reproduced_the_identity():
    rows = _temporal()
    reproduced = [row for row in rows if abs(row["edge_vs_persist_bal"]) < 1e-9]
    assert (len(reproduced), len(rows)) == (3, 4)
    assert f"{len(reproduced)} of {len(rows)} half-window sub-periods" in _disclosure()


def test_the_disclosure_names_the_sub_period_that_broke_and_its_direction():
    broke = [row for row in _temporal() if abs(row["edge_vs_persist_bal"]) >= 1e-9]
    assert [row["symbol"] for row in broke] == ["BTC-USD:early"]
    assert broke[0]["edge_vs_persist_bal"] < 0
    assert "early BTC, the model scored below persistence" in _disclosure()
    assert "it broke against the model" in _disclosure()


def test_the_disclosure_no_longer_folds_the_sub_periods_into_the_market_count():
    assert "markets + sub-periods" not in _disclosure()
    assert "not a window artifact" not in _disclosure()


def test_the_disclosure_keeps_the_market_and_long_history_figures():
    text = _disclosure()
    assert "<b>20 markets</b> (0 / 20)" in text
    assert "<b>up to 20 years</b>" in text
    assert "<b>0 divergences in 16,773 predictions</b>" in text
