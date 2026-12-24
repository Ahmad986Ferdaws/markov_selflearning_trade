"""evaluate() refuses a frame whose Close is one column per ticker.

A raw yfinance download has MultiIndex columns such as ('Close', 'SPY');
fetch_daily_history flattens them for that reason. Handed to evaluate()
unflattened, "Close" is still found among the columns and they are unique,
so history["Close"] is a DataFrame, and _validated_closes
(app/services/evaluation.py) failed on its `.dtype` with an AttributeError.
evaluate-cli catches ValueError only, so that would have been a traceback.
The frame is now refused with a ValueError that says what to do, as
data_cache._require_pinnable already does before pinning.

Offline and deterministic: a seeded 400-bar walk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

REFUSAL = "Close must be one column, not one per ticker; flatten the columns first"


def _closes(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))


def _index() -> pd.DatetimeIndex:
    return pd.bdate_range("2019-01-01", periods=400)


def _never_called(*args, **kwargs):
    raise AssertionError("a policy ran on a frame that should have been refused")


def test_a_single_ticker_multiindex_close_is_refused_with_a_value_error():
    frame = pd.DataFrame(_closes().reshape(-1, 1), index=_index(),
                         columns=pd.MultiIndex.from_tuples([("Close", "SPY")]))

    with pytest.raises(ValueError, match="Close must be one column") as refused:
        evaluate(frame, policies={"probe": _never_called})

    assert str(refused.value) == REFUSAL


def test_a_two_ticker_multiindex_close_is_refused_the_same_way():
    frame = pd.DataFrame(
        np.column_stack([_closes(3), _closes(4)]), index=_index(),
        columns=pd.MultiIndex.from_tuples([("Close", "SPY"), ("Close", "QQQ")]))

    with pytest.raises(ValueError, match="Close must be one column") as refused:
        evaluate(frame, policies={"probe": _never_called})

    assert str(refused.value) == REFUSAL


def test_the_same_closes_under_flat_columns_evaluate():
    frame = pd.DataFrame({"Close": _closes()}, index=_index())

    rep = evaluate(frame)

    assert rep.test_size > 0
    assert rep.accuracy.n > 0
