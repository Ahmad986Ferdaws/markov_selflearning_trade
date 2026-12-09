"""The health gates must refuse a window below 2 instead of averaging an
empty slice.

With window <= 1, `window // 2` is 0, so at t=0 the empty past slice passed
`len(past) >= 0` and np.mean([]) ran: health_from_signal(np.ones(5),
window=1), window=0, window=-4 and health_series(recs, nis_window=1) all
emitted 'RuntimeWarning: Mean of empty slice' into a suite that otherwise
runs warning-free.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from kalman.core import PairFilter, run_pair_filter
from kalman.data import synthetic_pair
from kalman.research import health_from_signal, health_series


@pytest.fixture(scope="module")
def recs():
    """A 20-step run of a diffuse PairFilter on synthetic level prices."""
    pair, _ = synthetic_pair(n=20)
    c1 = pair.p1["Close"].to_numpy(float)
    c2 = pair.p2["Close"].to_numpy(float)
    return run_pair_filter(c1, c2, PairFilter.diffuse(1e-8, 1e-9, 0.05))


@pytest.mark.parametrize("w", [1, 0, -4, 2.0, True])
def test_health_from_signal_refuses_a_window_below_two(w):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"^health_from_signal: window must be an int >= 2"):
            health_from_signal(np.ones(5), window=w)


@pytest.mark.parametrize("w", [1, 0, -4, 2.0, True])
def test_health_series_refuses_a_nis_window_below_two(recs, w):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"^health_series: nis_window must be an int >= 2"):
            health_series(recs, nis_window=w)


def test_window_of_two_runs_warning_free(recs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert health_from_signal(np.ones(5), window=2).all()
        assert health_from_signal(np.ones(5), window=np.int64(2)).all()
        healthy = health_series(recs, nis_window=2)
    # pinned from the unvalidated code: the gate itself is unchanged
    assert len(healthy) == 20
    assert np.flatnonzero(~healthy).tolist() == [12, 13, 14]
