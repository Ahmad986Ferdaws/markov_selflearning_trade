"""Each refusal of data_cache._require_pinnable, by its full message.

The other pin tests match only the symbol, so a check could be dropped or two
could trade places without a failure. Here every reason is pinned to the
frame that triggers it, including an index holding NaT and a frame with two
columns both named Close.

No I/O: the validator is called directly on frames built in memory.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from app.services.data_cache import _require_pinnable


def _frame(n: int = 5) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"Close": 100.0 + np.arange(n, dtype=float)}, index=idx)


def _series() -> pd.Series:
    return _frame()["Close"]


def _no_close_column() -> pd.DataFrame:
    return _frame().rename(columns={"Close": "Price"})


def _integer_index() -> pd.DataFrame:
    return _frame().reset_index(drop=True)


def _nat_in_the_index() -> pd.DataFrame:
    frame = _frame()
    frame.index = pd.DatetimeIndex(
        ["2024-01-01", "2024-01-02", pd.NaT, "2024-01-04", "2024-01-05"])
    return frame


def _duplicate_date() -> pd.DataFrame:
    frame = _frame()
    frame.index = frame.index[[0, 1, 1, 3, 4]]
    return frame


def _descending_dates() -> pd.DataFrame:
    return _frame().iloc[::-1]


def _two_close_columns() -> pd.DataFrame:
    frame = _frame()
    return pd.concat([frame, frame], axis=1)


def _text_closes() -> pd.DataFrame:
    return _frame().astype({"Close": str})


def _close_of(value: float):
    def build() -> pd.DataFrame:
        frame = _frame()
        frame.iloc[2, 0] = value
        return frame
    return build


@pytest.mark.parametrize(("bad_pull", "problem"), [
    pytest.param(pd.DataFrame, "the frame is empty", id="empty-frame"),
    pytest.param(_series, "the frame is empty", id="a-series"),
    pytest.param(_no_close_column, "there is no Close column", id="no-close"),
    pytest.param(_integer_index, "the index is not a DatetimeIndex without missing dates",
                 id="range-index"),
    pytest.param(_nat_in_the_index, "the index is not a DatetimeIndex without missing dates",
                 id="nat-in-the-index"),
    pytest.param(_duplicate_date, "the dates are not unique and increasing",
                 id="duplicate-date"),
    pytest.param(_descending_dates, "the dates are not unique and increasing",
                 id="descending-dates"),
    pytest.param(_two_close_columns, "Close is not one numeric column", id="two-close-columns"),
    pytest.param(_text_closes, "Close is not one numeric column", id="text-closes"),
    pytest.param(_close_of(np.nan), "every Close must be finite and positive", id="nan-close"),
    pytest.param(_close_of(0.0), "every Close must be finite and positive", id="zero-close"),
    pytest.param(_close_of(np.inf), "every Close must be finite and positive", id="inf-close"),
])
def test_each_unpinnable_pull_is_refused_with_its_own_reason(bad_pull, problem):
    message = f"refusing to pin the pull for SYM: {problem}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _require_pinnable(bad_pull(), "SYM")


def test_a_valid_frame_is_accepted():
    assert _require_pinnable(_frame(), "SYM") is None
