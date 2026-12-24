"""regime_feature and walk_forward_backtest (app/services/regime.py) refuse a multi-column frame by name.

Both took the closes as `history["Close"]` or, without that column,
`history.squeeze()`. squeeze() hands a frame with several columns back
unchanged, and a per-ticker (MultiIndex) frame keeps one Close column per
ticker, so the labelling code walked column labels instead of prices and
failed far from the cause: TypeError "ufunc 'isnan' not supported" in zscore
mode, KeyError in absolute mode. history_hash already refuses such a frame;
the two regime functions now do too, in one sentence. The data is synthetic
and seeded, so nothing is read from disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import regime_feature, walk_forward_backtest

MESSAGE = r"history needs one Close column \(or a single-column frame\), not one per ticker"


def _closes(rows: int = 300) -> pd.Series:
    rng = np.random.default_rng(0)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows)),
                     index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _no_close_column() -> pd.DataFrame:
    closes = _closes()
    return pd.DataFrame({"Open": closes, "High": closes * 1.01})


def _one_ticker_multiindex() -> pd.DataFrame:
    frame = pd.DataFrame({"SPY": _closes()})
    frame.columns = pd.MultiIndex.from_tuples([("Close", "SPY")])
    return frame


def _two_ticker_multiindex() -> pd.DataFrame:
    closes = _closes()
    frame = pd.DataFrame({"SPY": closes, "QQQ": closes * 2})
    frame.columns = pd.MultiIndex.from_tuples([("Close", "SPY"), ("Close", "QQQ")])
    return frame


BAD_FRAMES = [_no_close_column, _one_ticker_multiindex, _two_ticker_multiindex]
IDS = ["no-close-column", "one-ticker-multiindex", "two-ticker-multiindex"]


@pytest.mark.parametrize("build", BAD_FRAMES, ids=IDS)
def test_regime_feature_refuses_the_frame_by_name(build):
    with pytest.raises(ValueError, match=MESSAGE):
        regime_feature(build())


@pytest.mark.parametrize("build", BAD_FRAMES, ids=IDS)
@pytest.mark.parametrize("mode", ["zscore", "absolute"])
def test_the_backtest_refuses_the_frame_by_name_in_both_modes(build, mode):
    with pytest.raises(ValueError, match=MESSAGE):
        walk_forward_backtest(build(), mode=mode)


def test_a_close_frame_and_a_single_column_frame_give_the_same_feature():
    closes = _closes()

    named = regime_feature(pd.DataFrame({"Close": closes, "Volume": 1.0}), window=5, k=0.2)
    single = regime_feature(pd.DataFrame({"price": closes}), window=5, k=0.2)

    assert single == named
    assert named.state in ("bull", "bear", "sideways")
    assert sum(named.p_next.values()) == pytest.approx(1.0)
    # an estimate, not the 1/3 fallback a frame with nothing usable gets
    assert max(named.p_next.values()) > 0.4


def test_a_close_frame_and_a_single_column_frame_give_the_same_backtest():
    closes = _closes()

    named = walk_forward_backtest(pd.DataFrame({"Close": closes}), window=5, k=0.2)
    single = walk_forward_backtest(pd.DataFrame({"price": closes}), window=5, k=0.2)

    assert len(named.returns) > 2
    pd.testing.assert_series_equal(single.returns, named.returns)
    assert single.regime_mix == named.regime_mix
