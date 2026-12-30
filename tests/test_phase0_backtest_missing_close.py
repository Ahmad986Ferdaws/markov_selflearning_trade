"""The Phase 0 backtest skips a missing close; it never carries NaN into equity.

walk_forward_backtest takes `closes.pct_change(fill_method=None).dropna()`. A
NaN close makes two NaN returns (into the gap and out of it); without the
dropna they reach `position * NaN` and every later equity value is NaN.
tests/test_regime_missing_close_not_padded.py pins the fill_method keyword and
the labelling of a gap, not what the backtest does with it. Synthetic closes
only: no snapshot is read and nothing is downloaded.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.services.regime import regime_feature, walk_forward_backtest

ROWS = 300
GAP = 150
KNOBS = dict(window=10, k=0.2, fee_pct=0.1, slippage_pct=0.1)


def _history() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.01, ROWS)))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=ROWS, freq="D"))


def _gapped() -> pd.DataFrame:
    frame = _history()
    frame.iloc[GAP, 0] = np.nan
    return frame


def test_the_two_returns_that_touch_a_missing_close_are_dropped_not_scored():
    whole = walk_forward_backtest(_history(), **KNOBS)
    gapped_frame = _gapped()
    gapped = walk_forward_backtest(gapped_frame, **KNOBS)

    assert len(whole.returns) == 239
    assert len(gapped.returns) == 237               # the return into the gap and the one out of it
    assert gapped_frame.index[GAP] not in gapped.returns.index
    assert gapped_frame.index[GAP + 1] not in gapped.returns.index
    assert whole.returns.index.difference(gapped.returns.index).tolist() == [
        gapped_frame.index[GAP], gapped_frame.index[GAP + 1]]


def test_equity_returns_and_sharpe_stay_finite_across_the_gap():
    gapped = walk_forward_backtest(_gapped(), **KNOBS)

    assert np.isfinite(gapped.equity_curve.to_numpy()).all()
    assert np.isfinite(gapped.returns.to_numpy()).all()
    assert math.isfinite(gapped.annual_sharpe)
    assert gapped.annual_sharpe > 0
    assert (gapped.states == "bull").sum() > 0      # the strategy really held a position


def test_regime_feature_forecast_is_a_finite_distribution_with_a_missing_close():
    feature = regime_feature(_gapped())

    assert all(math.isfinite(value) for value in feature.p_next.values())
    assert sum(feature.p_next.values()) == pytest.approx(1.0)
