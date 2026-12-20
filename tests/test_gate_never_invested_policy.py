"""evaluate() says so when a policy never took a position on the test window.

A policy that stays in cash for the whole held-out region prints
"0.00%  0.00  0.00%  0  0.00%". Above a buy-and-hold row at -21% that reads as
the policy beating buy-and-hold by 21 points, although it never traded. A gate
of app/services/evaluation.py now appends "Policy '<name>' never took a
position on the test window" for every policy with num_trades == 0, the same
idea as the Phase 0 report's never-invested NOTE.

Offline and deterministic: a seeded falling walk, two injected constant
policies, and the pinned BTC-USD 3-year snapshot (where the baseline trades,
so the gate stays silent).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from app.services.evaluation import evaluate

ROOT = Path(__file__).resolve().parent.parent
PINNED = ROOT / "data" / "snapshots" / "BTC-USD_3y.pkl"
GATE_MARKER = "never took a position on the test window"


def _falling_frame() -> pd.DataFrame:
    closes = 100 * np.exp(np.cumsum(np.random.default_rng(2).normal(-0.002, 0.01, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if GATE_MARKER in w]


def test_a_baseline_that_stayed_in_cash_through_a_falling_market_is_flagged():
    rep = evaluate(_falling_frame())

    by_name = {p.name: p for p in rep.policies}
    assert by_name["baseline"].num_trades == 0          # premise: never invested
    assert by_name["baseline"].total_return == 0.0
    assert by_name["buy_hold"].total_return < -0.2      # premise: the 0.00% looks like a win

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Policy 'baseline' never took a position")
    assert hits[0].endswith(
        "its 0.00% return, 0 Sharpe and 0 drawdown are 0 by construction, not a result.")
    assert not any("buy_hold" in w for w in hits)


def test_only_the_injected_policy_that_never_invested_is_flagged():
    rep = evaluate(_falling_frame(),
                   policies={"flat": lambda c: 0.0, "long": lambda c: 1.0})

    by_name = {p.name: p for p in rep.policies}
    assert by_name["flat"].num_trades == 0
    assert by_name["long"].num_trades == 1

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Policy 'flat' never took a position")


def test_the_pinned_btc_run_trades_and_is_not_flagged():
    rep = evaluate(pd.read_pickle(PINNED), grid_k=(0.2, 0.35, 0.5, 0.75))

    assert min(p.num_trades for p in rep.policies) >= 1
    assert _gate_hits(rep) == []
