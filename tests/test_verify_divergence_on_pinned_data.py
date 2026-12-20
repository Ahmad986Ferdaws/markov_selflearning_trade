"""_verify_divergence's own selection and split run on pinned data in the suite.

scripts/_verify_divergence.py is the independent re-implementation behind the
"0 divergences in 5,425 predictions" claim of docs/16. Its exit-code tests
replace `select_and_test` with canned results and the engine-parity tests
cover only its helpers, so the function's own 70/30 split, its diversity
filter and its choice of (window, k) were unpinned: the split could move, the
filter could reverse, or the worst candidate could be chosen instead of the
best, without a test failing.

Here `select_and_test` runs on three pinned 3-year snapshots, read straight
from data/snapshots/ so nothing can be fetched: the early half of BTC-USD
(the one slice with a divergence, on day 9), the early half of SPY, and all
of NVDA. The chosen window, k and number of test days must equal the matching
row of results/robustness/summary.json, which the engine wrote independently.

Read-only: no main() is called and nothing is written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import app
import scripts._verify_divergence as verify

ROOT = Path(app.__file__).resolve().parent.parent
RECORD = json.loads((ROOT / "results" / "robustness" / "summary.json").read_text(encoding="utf-8"))
ROWS = {row["symbol"]: row for row in RECORD["assets"] + RECORD["temporal"]}


def _returns(symbol: str, early_half: bool) -> pd.Series:
    history = pd.read_pickle(ROOT / "data" / "snapshots" / f"{symbol}_3y.pkl")
    if early_half:
        history = history.iloc[: len(history) // 2]
    closes = history["Close"] if "Close" in history.columns else history.squeeze()
    return closes.pct_change(fill_method=None).dropna()


@pytest.mark.parametrize(
    ("symbol", "early_half", "row", "observed"),
    [
        ("BTC-USD", True, "BTC-USD:early", (30, 0.35, 164, 1, [9])),
        ("SPY", True, "SPY:early", (30, 0.35, 112, 0, [])),
        ("NVDA", False, "NVDA", (30, 0.35, 224, 0, [])),
    ],
    ids=["BTC-USD:early", "SPY:early", "NVDA"],
)
def test_select_and_test_agrees_with_the_robustness_record(symbol, early_half, row, observed):
    window, k, n, divergences, indices = verify.select_and_test(_returns(symbol, early_half))

    committed = ROWS[row]
    assert (window, k, n) == (committed["chosen_window"], committed["chosen_k"], committed["n_test"])
    assert (divergences, list(indices)) == (observed[3], observed[4])
    assert (window, k, n, divergences, list(indices)) == observed
