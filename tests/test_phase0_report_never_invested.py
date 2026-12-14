"""The Phase 0 cost NOTE stays quiet when the strategy never held a position.

The regime strategy is long only in bull. On a steady decline no bull day is
ever scored, so both backtests stay flat and both Sharpe figures are 0.0. The
report used to read that 0.0 >= 0.0 as a cost anomaly and print "Costs should
typically lower Sharpe vs no-cost run." It now says the strategy never held a
position instead. load_or_fetch is monkeypatched: nothing is read or fetched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import run_phase0_report, walk_forward_backtest


def _decline(rows: int = 300) -> pd.DataFrame:
    closes = 100 * np.cumprod(np.full(rows, 0.995))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def test_a_never_invested_strategy_gets_the_never_held_note_not_the_cost_note(monkeypatch):
    frame = _decline()
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))

    out = run_phase0_report(symbol="DOWN")

    bt = walk_forward_backtest(frame, fee_pct=0.3, slippage_pct=0.5)
    assert len(bt.returns) >= 2                      # the backtest did score days
    assert not (bt.states == "bull").any()           # ...but never a bull one
    assert "With cost — Sharpe: 0.000" in out
    assert ("NOTE: the strategy never held a position (no bull day was scored), so both "
            "Sharpe figures are 0 by construction; costs had nothing to act on.") in out
    assert "Costs should typically lower Sharpe" not in out
