"""_causal_z must refuse a z-score window below 2 instead of returning an
all-NaN signal.

The sample std over one value (or none) is NaN, so _causal_z(resid, 0) and
_causal_z(resid, 1) returned NaN on every bar with no error: a z_window typo
made a variant permanently flat through the stale-data gate. All three OLS
producers pass z_window straight through, so they inherit the check.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.research import _causal_z, signals_static_ols


@pytest.mark.parametrize("window", [0, 1, -1, 2.0, True])
def test_window_below_two_or_not_int_is_refused(window):
    with pytest.raises(ValueError, match=r"^z_window must be an int >= 2, got "):
        _causal_z(np.arange(10.0), window)


def test_two_bar_window_is_the_smallest_accepted():
    z = _causal_z(np.arange(10.0), 2)
    assert np.isnan(z[:2]).all()
    # resid[t] - mean(resid[t-2:t]) = 1.5 over a sample std of sqrt(0.5)
    assert z[2:] == pytest.approx(np.full(8, 1.5 / np.sqrt(0.5)))
    assert z[2] == pytest.approx(2.1213203435596424)


def test_numpy_int_window_is_accepted():
    r = np.random.default_rng(0).normal(size=100)
    assert np.array_equal(_causal_z(r, np.int64(20)), _causal_z(r, 20), equal_nan=True)


def test_ols_producer_passes_a_bad_z_window_through_to_the_check():
    pair, _ = synthetic_pair(n=400)
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    with pytest.raises(ValueError, match="z_window must be an int >= 2"):
        signals_static_ols(y, x, 200, z_window=0)
    with pytest.raises(ValueError, match="z_window must be an int >= 2"):
        signals_static_ols(y, x, 200, z_window=1)
