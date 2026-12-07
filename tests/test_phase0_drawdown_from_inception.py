"""Phase 0 max drawdown must count a loss on the first scored day.

walk_forward_backtest measured drawdown against `eq.cummax()` alone, so the
first equity point was its own peak: a strategy that lost 5% on day one and
never recovered a new high reported a 0% drawdown. Capital at inception (1.0)
is a peak too, exactly as the daily engine already treats it
(`eq_s.cummax().clip(lower=1.0)` in app/services/evaluation.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.data_cache import load_or_fetch
from app.services.regime import walk_forward_backtest

MIN_TRAIN = 80


def _uptrend_with_a_loss_on_the_first_scored_day() -> pd.DataFrame:
    """200 closes: about +1% a day (trailing label 'bull'), then one -5% day at step MIN_TRAIN."""
    rng = np.random.default_rng(7)
    daily = 0.01 + rng.normal(0.0, 0.001, 199)
    daily[MIN_TRAIN] = -0.05
    closes = 100.0 * np.cumprod(np.concatenate([[1.0], 1.0 + daily]))
    index = pd.date_range("2021-01-01", periods=200, freq="D")
    return pd.DataFrame({"Close": closes}, index=index)


def _drawdown_without_the_inception_peak(equity: pd.Series) -> float:
    """The old formula: the first equity point is its own high-water mark."""
    roll_max = equity.cummax()
    return float(((equity - roll_max) / roll_max).min())


def test_a_loss_on_the_first_scored_day_is_a_drawdown():
    bt = walk_forward_backtest(_uptrend_with_a_loss_on_the_first_scored_day(),
                               window=5, k=0.0, min_train=MIN_TRAIN)
    # the setup really is "long into a -5% day, then never below that level again"
    assert bt.states.iloc[0] == "bull"
    assert bt.returns.iloc[0] == pytest.approx(-0.05)
    assert bt.equity_curve.iloc[:3].tolist() == pytest.approx([0.95, 0.95, 0.95])
    assert int((bt.returns < 0).sum()) == 1
    assert _drawdown_without_the_inception_peak(bt.equity_curve) == 0.0   # what was reported

    assert bt.max_drawdown == pytest.approx(-0.05)


def test_first_day_loss_with_costs_is_measured_from_starting_capital():
    bt = walk_forward_backtest(_uptrend_with_a_loss_on_the_first_scored_day(),
                               window=5, k=0.0, fee_pct=0.3, slippage_pct=0.5, min_train=MIN_TRAIN)
    # day one: 0.8% of capital to enter, then the position loses 5%
    assert bt.equity_curve.iloc[0] == pytest.approx(1.0 - 0.05 - 0.008)
    # the curve bottoms out before it ever exceeds 1.0, so the whole fall is from inception
    trough = int(bt.equity_curve.to_numpy().argmin())
    assert float(bt.equity_curve.iloc[:trough + 1].max()) < 1.0
    assert bt.max_drawdown == pytest.approx(float(bt.equity_curve.min()) - 1.0)


@pytest.mark.parametrize("window, k, fee_pct, slippage_pct, expected", [
    (20, 0.5, 0.0, 0.0, -0.14999930990194618),
    (20, 0.5, 0.3, 0.5, -0.2097895702196284),
    (30, 0.2, 0.0, 0.0, -0.19606302242642282),
    (30, 0.2, 0.3, 0.5, -0.26752067095938625),
])
def test_pinned_btc_drawdown_is_unchanged_by_the_inception_peak(window, k, fee_pct, slippage_pct, expected):
    history, _ = load_or_fetch("BTC-USD", years=3)
    bt = walk_forward_backtest(history, window=window, k=k, fee_pct=fee_pct, slippage_pct=slippage_pct)
    # the published curve first reaches its trough after a high above 1.0, so
    # the inception peak never binds and the old and new formulas agree
    assert bt.max_drawdown == _drawdown_without_the_inception_peak(bt.equity_curve)
    assert bt.max_drawdown == pytest.approx(expected, abs=1e-9)
