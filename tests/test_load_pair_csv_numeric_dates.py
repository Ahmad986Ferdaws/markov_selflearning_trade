"""load_pair_csv must refuse a numeric date column.

pd.to_datetime reads numbers as nanoseconds since 1970, so a CSV written with
a default RangeIndex, with yyyymmdd integers, or with a float column first
loaded as unique, increasing timestamps a few nanoseconds apart. The frame
then passed validation and the two legs were joined by row number, not date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.data import load_pair_csv

N = 300
DATES = pd.bdate_range("2020-01-01", periods=N)


def _prices(seed: int) -> pd.DataFrame:
    close = 100.0 + np.random.default_rng(seed).uniform(0.0, 10.0, N)
    return pd.DataFrame({"Open": close * 1.001, "Close": close})


def _load(tmp_path, frame1: pd.DataFrame, frame2: pd.DataFrame, **to_csv):
    frame1.to_csv(tmp_path / "p1.csv", **to_csv)
    frame2.to_csv(tmp_path / "p2.csv", **to_csv)
    return load_pair_csv(tmp_path / "p1.csv", tmp_path / "p2.csv")


def test_a_csv_written_with_the_default_range_index_is_rejected(tmp_path):
    with pytest.raises(ValueError, match=r"p1\.csv: date column 'Unnamed: 0' is numeric; "
                                         r"write dates as text such as 2020-01-31"):
        _load(tmp_path, _prices(1), _prices(2))            # index=True writes 0, 1, 2, ...


def test_yyyymmdd_integers_in_the_date_column_are_rejected(tmp_path):
    def frame(seed: int) -> pd.DataFrame:
        f = _prices(seed)
        f.insert(0, "Date", 20200101 + np.arange(N))
        return f
    with pytest.raises(ValueError, match="date column 'Date' is numeric"):
        _load(tmp_path, frame(1), frame(2), index=False)


def test_a_float_first_column_is_not_taken_for_dates(tmp_path):
    def frame(seed: int) -> pd.DataFrame:
        f = _prices(seed)
        f.insert(0, "Volume", 1_000_000.0 + np.arange(N))
        return f
    with pytest.raises(ValueError, match="date column 'Volume' is numeric"):
        _load(tmp_path, frame(1), frame(2), index=False)


def test_iso_text_dates_load_even_when_date_is_the_last_column(tmp_path):
    def frame(seed: int) -> pd.DataFrame:
        f = _prices(seed)
        f["Date"] = DATES.strftime("%Y-%m-%d")             # Open, Close, Date
        return f
    pair = _load(tmp_path, frame(1), frame(2), index=False)
    assert pair.p1.index.equals(DATES)
    assert pair.p2.index.equals(DATES)
    assert list(pair.p1.columns) == ["Open", "Close"]
    assert pair.p1["Close"].to_numpy() == pytest.approx(_prices(1)["Close"].to_numpy())
