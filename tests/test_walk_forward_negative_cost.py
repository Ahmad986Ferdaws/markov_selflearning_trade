"""walk_forward_backtest (app/services/regime.py) refuses a negative or non-finite fee or slippage.

Only the sum of the two rates was checked, so fee_pct=-5 passed and every turn
PAID the strategy: on the pinned BTC snapshot the Phase 0 backtest's final
equity went from 0.98 to 2.17. A pair such as (150, -60) passed too, because it
adds up to 90. evaluate() refuses each rate on its own ("cost percentages must
be finite and nonnegative"); the Phase 0 backtest now uses the same rule and
message. The history is synthetic and seeded, so nothing is read from disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import BacktestResult, walk_forward_backtest

MESSAGE = "cost percentages must be finite and nonnegative"


def _history(rows: int = 300) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.mark.parametrize("fee_pct, slippage_pct", [
    (-5, 0.0), (0.0, -0.1), (150, -60), (float("inf"), 0.0),
], ids=["negative-fee", "negative-slippage", "negative-hidden-by-the-sum", "infinite-fee"])
def test_a_negative_or_non_finite_rate_is_refused(fee_pct, slippage_pct):
    with pytest.raises(ValueError, match=MESSAGE):
        walk_forward_backtest(_history(), fee_pct=fee_pct, slippage_pct=slippage_pct)


@pytest.mark.parametrize("fee_pct, slippage_pct", [(0, 0), (0.3, 0.5)], ids=["free", "default-costs"])
def test_zero_and_ordinary_costs_still_run(fee_pct, slippage_pct):
    bt = walk_forward_backtest(_history(), fee_pct=fee_pct, slippage_pct=slippage_pct)

    assert isinstance(bt, BacktestResult)
    assert len(bt.returns) > 2


def test_a_cost_never_raises_a_return_above_the_free_run():
    # window=5, k=0.2 so the strategy does turn over and the cost is really charged
    history = _history()
    free = walk_forward_backtest(history, window=5, k=0.2)
    paid = walk_forward_backtest(history, window=5, k=0.2, fee_pct=0.3, slippage_pct=0.5)

    assert (paid.states == "bull").any()
    assert (paid.returns <= free.returns).all()
    assert paid.equity_curve.iloc[-1] < free.equity_curve.iloc[-1]
