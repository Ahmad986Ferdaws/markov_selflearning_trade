"""regime_feature (app/services/regime.py) takes a NumPy integer window.

The window check added to regime_feature used a bare isinstance(window, int),
so np.int64(20) was refused with "must be an integer >= 2" while define_states,
walk_forward_backtest and evaluate() accept the same value. The rule is now the
one forecast() and evaluate() use: NumPy integers count, bools of either kind
and floats do not. Synthetic closes only, no network.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import regime_feature


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.mark.parametrize("window", [np.int64(20), np.int32(20)])
def test_a_numpy_integer_window_gives_the_same_feature_as_the_python_int(window):
    history = _history()
    assert regime_feature(history, window=window) == regime_feature(history, window=20)


@pytest.mark.parametrize("window", [np.int64(1), True, np.bool_(True), 20.0, np.float64(20.0)])
def test_small_boolean_and_float_windows_are_still_refused(window):
    with pytest.raises(ValueError, match="regime window must be an integer >= 2"):
        regime_feature(_history(), window=window)
