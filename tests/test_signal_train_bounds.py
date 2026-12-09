"""signals_static_ols and signals_kalman must refuse a training window that is
not a real slice of the series.

Neither producer checked its bounds: train_end=0 fit an empty design (beta 0.0
on every bar), train_end=1 an exactly-determined one-bar fit, and
train_end=-5 wrapped to bars [0, 395), i.e. it fitted on the whole future it
then traded. qualify_pair already refuses negative bounds for this reason.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.research import signals_kalman, signals_static_ols

N = 400
BAD = [(0, -5), (0, 0), (0, 2), (-10, 200), (0, 401), (300, 200)]
GOOD = [(0, 3), (0, 200)]


@pytest.fixture(scope="module")
def logs():
    pair, _ = synthetic_pair(n=N)
    return (np.log(pair.p1["Close"].to_numpy(float)),
            np.log(pair.p2["Close"].to_numpy(float)))


def _static(y, x, start, end):
    return signals_static_ols(y, x, end, train_start=start)


def _kalman(y, x, start, end):
    return signals_kalman(y, x, 1e-5, 1e-6, 1e-3, end, train_start=start)


PRODUCERS = [("signals_static_ols", _static), ("signals_kalman", _kalman)]


@pytest.mark.parametrize("name,producer", PRODUCERS)
@pytest.mark.parametrize("start,end", BAD)
def test_out_of_range_or_short_training_window_is_refused(logs, name, producer, start, end):
    y, x = logs
    with pytest.raises(ValueError, match=rf"^{name}: training window \[{start}, {end}\) "
                                         rf"must lie inside the {N}-bar series"):
        producer(y, x, start, end)


@pytest.mark.parametrize("name,producer", PRODUCERS)
@pytest.mark.parametrize("start,end", [(True, 200), (0, 200.0), (np.bool_(False), 200)])
def test_non_int_bounds_are_refused(logs, name, producer, start, end):
    y, x = logs
    with pytest.raises(ValueError, match=f"^{name}: training window"):
        producer(y, x, start, end)


@pytest.mark.parametrize("name,producer", PRODUCERS)
@pytest.mark.parametrize("start,end", GOOD)
def test_valid_training_window_still_produces_signals(logs, name, producer, start, end):
    y, x = logs
    z, beta = producer(y, x, start, end)[:2]
    assert len(z) == len(beta) == N
    assert np.isfinite(beta).all()


def test_numpy_int_bounds_are_accepted(logs):
    y, x = logs
    a = signals_static_ols(y, x, 200)
    b = signals_static_ols(y, x, np.int64(200), train_start=np.int64(0))
    assert np.array_equal(a[1], b[1])
