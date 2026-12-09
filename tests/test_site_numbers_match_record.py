"""Every number design/index.html prints is the one in the headline run record.

The site hard-codes the BTC-USD headline figures in its markup and inline script:
the hero cells, the race lanes, the anatomy rows, the method tag, the chart legend
and aria-label, the results table, the ticker tape, the footer chips and the two
equity-curve arrays. Nothing tied them to results/BTC-USD_4a150b23.json, so a re-run
that moved a figure would leave the page quietly stale. These read both files as
text (regexes, no HTML parser) and format each record value the way the page does:
one decimal, U+2212 for negatives. Read-only: nothing under results/ or design/ is
written.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"
HEADLINE = ROOT / "results" / "BTC-USD_4a150b23.json"

MINUS = "−"
_TABLE_ROWS = {"baseline": "Regime baseline", "buy_hold": "Buy &amp; hold"}


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _record() -> dict:
    return json.loads(HEADLINE.read_text(encoding="utf-8"))


def _policy(name: str) -> dict:
    (policy,) = [p for p in _record()["policies"] if p["name"] == name]
    return policy


def _num(value: float, places: int = 1) -> str:
    """``value`` at ``places`` decimals, with U+2212 instead of '-' for negatives."""
    text = f"{abs(value):.{places}f}"
    return MINUS + text if value < 0 else text


def _pct(fraction: float, places: int = 1) -> str:
    return _num(fraction * 100, places) + "%"


def _array(name: str) -> list[float]:
    match = re.search(r"const " + name + r"=\[([^\]]*)\]", _page())
    assert match, f"the inline script no longer defines {name}"
    return [float(v) for v in match.group(1).split(",")]


def _ticker() -> dict[str, str]:
    match = re.search(r"const items=\[(.*?)\];", _page(), re.DOTALL)
    assert match, "the ticker tape's items array is gone"
    return dict(re.findall(r"\['([^']+)','([^']*)','[^']*'\]", match.group(1)))


# --- hero ------------------------------------------------------------------------------
def test_the_hero_cells_show_the_test_length_and_hit_rate():
    acc = _record()["accuracy"]
    page = _page()
    assert f'<div class="v">{acc["n"]}&nbsp;<small>days</small></div>' in page
    assert f'<div class="v">{_num(acc["hit_rate"] * 100)}<small>%</small></div>' in page


# --- race and anatomy ------------------------------------------------------------------
def test_the_race_lanes_count_up_to_model_persistence_and_naive_hit_rates():
    acc = _record()["accuracy"]
    targets = re.findall(r'<div class="val" data-to="([^"]+)" data-suf="%">', _page())
    expected = [_num(acc[k] * 100) for k in ("hit_rate", "persistence_hit_rate", "naive_hit_rate")]
    assert targets == expected


def test_the_anatomy_rows_split_stay_and_switch_days():
    acc = _record()["accuracy"]
    n, n_switch = acc["n"], acc["n_switch"]
    stay = n - n_switch
    hits = round(acc["switch_recall"] * n_switch)
    page = _page()
    assert f"<b>{stay}</b> / {stay}" in page
    assert f"<b>{hits}</b> / {n_switch}" in page
    widths = re.findall(r'<div class="arow" data-w="([^"]+)">', page)
    assert widths == [_num(stay / n * 100), _num(n_switch / n * 100)]


# --- method ----------------------------------------------------------------------------
def test_the_method_tag_names_the_chosen_window_and_k():
    rec = _record()
    assert f'<span class="tag">window = {rec["chosen_window"]} · k = {rec["chosen_k"]} · z-score</span>' in _page()


# --- equity chart ----------------------------------------------------------------------
def test_the_chart_legend_shows_both_total_returns():
    page = _page()
    assert f'Regime baseline <b>{_pct(_policy("baseline")["total_return"])}</b>' in page
    assert f'Buy &amp; hold <b>{_pct(_policy("buy_hold")["total_return"])}</b>' in page


def test_the_chart_aria_label_names_both_returns_and_the_test_length():
    match = re.search(r'<svg id="equity"[^>]*aria-label="([^"]*)"', _page())
    assert match, "the equity chart lost its aria-label"
    label = match.group(1)
    assert _pct(_policy("baseline")["total_return"]) in label
    assert _pct(_policy("buy_hold")["total_return"]) in label
    assert f'over {_record()["accuracy"]["n"]} days' in label


@pytest.mark.parametrize(("array", "policy"), [("BD", "baseline"), ("HD", "buy_hold")])
def test_the_chart_arrays_end_at_the_policy_total_return(array, policy):
    values = _array(array)
    assert len(values) == 165
    assert f"{values[-1]:.1f}" == f'{_policy(policy)["total_return"] * 100:.1f}'


# --- results table ---------------------------------------------------------------------
@pytest.mark.parametrize(("name", "label"), list(_TABLE_ROWS.items()))
def test_each_results_table_row_matches_its_policy(name, label):
    match = re.search(r'<tr><th scope="row">' + re.escape(label) + r"</th>(.*?)</tr>", _page())
    assert match, f"no results-table row for {label}"
    cells = re.findall(r"<td[^>]*>([^<]*)</td>", match.group(1))
    p = _policy(name)
    assert cells == [
        _pct(p["total_return"]),
        _num(p["sharpe"], 2),
        _pct(p["max_drawdown"]),
        str(p["num_trades"]),
        _pct(p["total_cost"]),
    ]


# --- ticker and footer -----------------------------------------------------------------
def test_the_ticker_tape_items_match_the_record():
    rec, ticker = _record(), _ticker()
    acc, base, hold = rec["accuracy"], _policy("baseline"), _policy("buy_hold")
    assert ticker["TEST"] == f'n={acc["n"]}'
    assert ticker["HIT"] == _pct(acc["hit_rate"])
    assert ticker["PERSIST"] == _pct(acc["persistence_hit_rate"])
    assert ticker["SWITCH·DAYS"] == f'{round(acc["switch_recall"] * acc["n_switch"])}/{acc["n_switch"]}'
    assert ticker["BASELINE"] == _pct(base["total_return"])
    assert ticker["HOLD"] == _pct(hold["total_return"])
    assert ticker["SHARPE"] == _num(base["sharpe"], 2)
    assert ticker["MAX·DD"] == _pct(base["max_drawdown"])


def test_the_footer_chips_name_the_symbol_test_length_and_data_hash():
    rec = _record()
    page = _page()
    assert f'<span>{rec["symbol"]} · n={rec["accuracy"]["n"]}</span>' in page
    assert f'<span>DATA {rec["data_hash"][:8]}</span>' in page
