"""evaluate() refuses a Close column that is not integer or float.

_validated_closes (app/services/evaluation.py) accepts only the dtype kinds
"iuf". The existing dtype tests send an object column and a complex one, so
adding "b" to that string survived the whole suite: a boolean Close (for
example a mis-read CSV flag column) would then be hashed and evaluated as
prices 0 and 1. Pinned here for bool, complex, datetime and timedelta
columns, each refused with the exact message before any policy is called.

Offline and deterministic: 400 business days of hand-built values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

N = 400


def _index() -> pd.DatetimeIndex:
    return pd.bdate_range("2019-01-01", periods=N)


def _close_of(dtype: str) -> np.ndarray:
    if dtype == "bool":
        return np.ones(N, dtype=bool)        # all True: positive and finite if taken as 1.0
    if dtype == "complex128":
        return np.linspace(100, 120, N).astype("complex128")
    if dtype == "datetime64[ns]":
        return pd.date_range("2001-01-01", periods=N).to_numpy().astype("datetime64[ns]")
    if dtype == "timedelta64[ns]":
        return pd.to_timedelta(np.arange(1, N + 1), unit="D").to_numpy().astype("timedelta64[ns]")
    raise AssertionError(dtype)


@pytest.mark.parametrize("dtype", ["bool", "complex128", "datetime64[ns]", "timedelta64[ns]"])
def test_a_close_column_that_is_not_integer_or_float_is_refused_before_any_policy(dtype):
    frame = pd.DataFrame({"Close": _close_of(dtype)}, index=_index())
    assert str(frame["Close"].dtype) == dtype
    calls: list[tuple] = []

    def probe(*args, **kwargs):
        calls.append(args)
        return 0.0

    with pytest.raises(ValueError, match="^Close prices must be real numeric values$"):
        evaluate(frame, policies={"probe": probe})

    assert calls == []


def test_an_int64_close_column_is_accepted():
    rng = np.random.default_rng(3)
    closes = np.round(10_000 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N)))).astype("int64")
    frame = pd.DataFrame({"Close": closes}, index=_index())
    assert frame["Close"].dtype.kind == "i"

    rep = evaluate(frame)

    assert rep.test_size > 0
    assert rep.accuracy.n > 0
