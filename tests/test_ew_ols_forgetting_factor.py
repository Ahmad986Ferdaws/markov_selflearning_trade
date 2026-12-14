"""signals_ew_ols must refuse a forgetting factor outside (0, 1].

The recursive covariance is divided by lam on every bar with no check:
lam=0 raised a divide-by-zero RuntimeWarning and filled the state with
inf/NaN, lam=1.5 let the covariance grow without bound, and lam=-0.5 flipped
its sign every bar, all accepted silently.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.research import signals_ew_ols

N = 400


@pytest.fixture(scope="module")
def logs():
    pair, _ = synthetic_pair(n=N)
    return (np.log(pair.p1["Close"].to_numpy(float)),
            np.log(pair.p2["Close"].to_numpy(float)))


@pytest.mark.parametrize("lam", [0.0, -0.5, 1.5, float("nan"), float("inf"), True])
def test_lam_outside_zero_one_is_refused_before_any_arithmetic(logs, lam):
    y, x = logs
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # lam=0 must not surface as a RuntimeWarning
        with pytest.raises(ValueError, match=r"^signals_ew_ols: lam must be a forgetting "
                                             r"factor in \(0, 1\], got "):
            signals_ew_ols(y, x, lam=lam)


@pytest.mark.parametrize("lam", [1.0, 0.99, np.float64(0.99)])
def test_valid_lam_runs_warning_free_and_is_finite(logs, lam):
    y, x = logs
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z, beta = signals_ew_ols(y, x, lam=lam)
    assert len(z) == len(beta) == N
    assert np.isfinite(beta).all()


def test_default_lam_is_point_nine_nine(logs):
    y, x = logs
    default = signals_ew_ols(y, x)
    explicit = signals_ew_ols(y, x, lam=0.99)
    assert np.array_equal(default[0], explicit[0], equal_nan=True)
    assert np.array_equal(default[1], explicit[1])
