"""load_pair_csv names the file and the column when a date cannot be parsed.

pd.to_datetime's own error is a multi-line hint ('time data "not a date"
doesn't match format ... You might want to try: ...') that names neither the
file nor the column. Every other refusal in the adapter starts with the path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.data import load_pair_csv

N = 300
DATES = pd.bdate_range("2015-01-01", periods=N)


def _frame(seed: int, dates) -> pd.DataFrame:
    close = 100.0 + np.random.default_rng(seed).uniform(0.0, 10.0, N)
    return pd.DataFrame({"Date": dates, "Open": close * 1.001, "Close": close})


def _load(tmp_path, dates1, dates2):
    _frame(1, dates1).to_csv(tmp_path / "p1.csv", index=False)
    _frame(2, dates2).to_csv(tmp_path / "p2.csv", index=False)
    return load_pair_csv(tmp_path / "p1.csv", tmp_path / "p2.csv")


def _iso() -> list[str]:
    return list(DATES.strftime("%Y-%m-%d"))


def test_a_cell_that_is_not_a_date_names_the_file_and_the_column(tmp_path):
    bad = _iso()
    bad[150] = "not a date"
    with pytest.raises(ValueError, match=r"p2\.csv: date column 'Date' holds a value "
                                         r"that is not a date \(.*not a date") as exc:
        _load(tmp_path, _iso(), bad)
    assert "\n" not in str(exc.value)                 # the first line of the pandas hint only
    assert "You might want to try" not in str(exc.value)   # no dangling lead-in to the hint
    assert isinstance(exc.value.__cause__, ValueError)


def test_day_first_dates_get_the_same_named_error(tmp_path):
    day_first = list(DATES.strftime("%d/%m/%Y"))      # 01/01/2015 ... then 13/01/2015
    assert day_first[0] == "01/01/2015" and "13/01/2015" in day_first
    with pytest.raises(ValueError, match=r"p1\.csv: date column 'Date' holds a value "
                                         r"that is not a date \(") as exc:
        _load(tmp_path, day_first, _iso())
    assert "\n" not in str(exc.value)


def test_the_first_column_is_named_when_there_is_no_date_header(tmp_path):
    frame = _frame(1, _iso()).rename(columns={"Date": "when"})
    frame.loc[5, "when"] = "not a date"
    frame.to_csv(tmp_path / "p1.csv", index=False)
    _frame(2, _iso()).to_csv(tmp_path / "p2.csv", index=False)
    with pytest.raises(ValueError, match=r"p1\.csv: date column 'when' holds a value "
                                         r"that is not a date"):
        load_pair_csv(tmp_path / "p1.csv", tmp_path / "p2.csv")


def test_a_clean_iso_file_still_loads_every_bar(tmp_path):
    pair = _load(tmp_path, _iso(), _iso())
    assert len(pair) == N
    assert pair.index.equals(DATES)
    assert pair.p1["Close"].iloc[0] == pytest.approx(
        100.0 + np.random.default_rng(1).uniform(0.0, 10.0, N)[0])


def test_a_numeric_date_column_keeps_its_own_message(tmp_path):
    numeric = 20150101 + np.arange(N)
    with pytest.raises(ValueError, match=r"p1\.csv: date column 'Date' is numeric; "
                                         r"write dates as text such as 2020-01-31"):
        _load(tmp_path, numeric, numeric)
