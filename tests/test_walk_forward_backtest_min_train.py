"""walk_forward_backtest (app/services/regime.py) refuses a negative or non-integer min_train.

The walk is `for t in range(min_train, len(returns))` and reads the label
lists and `returns.iloc[t]` by position, so a negative start wrapped to the
tail: min_train=-5 scored the LAST five days first and then again in their own
place (375 steps against 370, five duplicated dates). A float start raised a
bare TypeError from range(). evaluate()'s own walk already refuses a negative
start. The history is synthetic and seeded, so nothing is read from disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import walk_forward_backtest

MESSAGE = "min_train must be a non-negative integer"


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.mark.parametrize("min_train", [-5, -1, 2.5, True, "60"],
                         ids=["minus-five", "minus-one", "float", "bool", "string"])
def test_a_negative_or_non_integer_min_train_is_refused(min_train):
    with pytest.raises(ValueError, match=MESSAGE):
        walk_forward_backtest(_history(), min_train=min_train)


def test_zero_is_accepted_and_scores_each_day_once():
    bt = walk_forward_backtest(_history(), min_train=0)

    assert len(bt.returns) > 2
    assert bt.returns.index.is_unique
    assert bt.returns.index.is_monotonic_increasing


def test_a_numpy_integer_gives_the_same_returns_as_the_plain_one():
    history = _history()

    plain = walk_forward_backtest(history, min_train=60)
    numpy_int = walk_forward_backtest(history, min_train=np.int64(60))

    pd.testing.assert_series_equal(numpy_int.returns, plain.returns)


def test_the_default_call_scores_each_day_once():
    bt = walk_forward_backtest(_history())

    assert len(bt.returns) > 2
    assert bt.returns.index.is_unique
