"""signals_rolling_ols must refuse a fit window below 3 bars or not shorter
than the series.

The loop ran from `window` with no check: window=0 fitted an empty design
(beta 0.0 on every bar), window=1 exactly-determined one-bar fits, window=-3
died in numpy with 'negative dimensions', and window >= len(y) returned an
all-NaN z, i.e. a variant that is silently flat forever.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.research import signals_rolling_ols

N = 400


@pytest.fixture(scope="module")
def logs():
    pair, _ = synthetic_pair(n=N)
    return (np.log(pair.p1["Close"].to_numpy(float)),
            np.log(pair.p2["Close"].to_numpy(float)))


@pytest.mark.parametrize("window", [0, 1, 2, -3, 400, 2.5, True])
def test_window_outside_three_to_series_length_is_refused(logs, window):
    y, x = logs
    with pytest.raises(ValueError, match=r"^signals_rolling_ols: window must be an int "
                                         rf"in \[3, {N}\), got "):
        signals_rolling_ols(y, x, window=window)


def test_default_window_is_unchanged(logs):
    y, x = logs
    z, beta = signals_rolling_ols(y, x, window=120)
    z_np, beta_np = signals_rolling_ols(y, x, window=np.int64(120))
    assert np.isnan(beta[:120]).all()
    assert np.isfinite(beta[120:]).all()
    assert np.array_equal(beta, beta_np, equal_nan=True)
    assert np.array_equal(z, z_np, equal_nan=True)
