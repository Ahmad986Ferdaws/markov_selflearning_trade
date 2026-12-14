"""backtest must refuse out-of-range slices and misaligned signal arrays.

kalman.research.backtest sliced pair, z, beta and healthy with Python slice
semantics and no checks: a negative start ran the LAST bars with a negative
warm-up count, an end past the pair was silently truncated, signal arrays of
the wrong length were accepted, and a short healthy array surfaced as an
IndexError deep in the loop. qualify_pair already refuses such bounds for the
same lookahead/truncation reasons; backtest now does too.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import backtest, signals_static_ols
from kalman.strategy import StrategyConfig

N = 400


@pytest.fixture(scope="module")
def setup():
    pair, _ = synthetic_pair(n=N)
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    z, beta = signals_static_ols(y, x, 200)
    return pair, z, beta


def _bt(pair, z, beta, **kw):
    return backtest(pair, z, beta, StrategyConfig(), LedgerConfig(), **kw)


def test_negative_start_is_refused(setup):
    pair, z, beta = setup
    with pytest.raises(ValueError, match="start must be >= 0"):
        _bt(pair, z, beta, start=-50)


def test_end_past_the_pair_is_refused_not_truncated(setup):
    pair, z, beta = setup
    with pytest.raises(ValueError, match="end must be <= len"):
        _bt(pair, z, beta, start=300, end=10**6)


def test_empty_or_reversed_slice_is_refused(setup):
    pair, z, beta = setup
    with pytest.raises(ValueError, match="start must be < end"):
        _bt(pair, z, beta, start=300, end=300)


@pytest.mark.parametrize("bad", [1.5, True, "0"])
def test_non_int_bounds_are_refused(setup, bad):
    pair, z, beta = setup
    with pytest.raises(ValueError, match="start must be an int"):
        _bt(pair, z, beta, start=bad)


def test_numpy_int_bounds_are_accepted(setup):
    pair, z, beta = setup
    led = _bt(pair, z, beta, start=np.int64(300), end=np.int64(400))
    assert len(led) == 100


def test_signal_arrays_longer_than_the_pair_are_refused(setup):
    pair, z, beta = setup
    z_long = np.concatenate([z, np.zeros(100)])
    beta_long = np.concatenate([beta, np.ones(100)])
    with pytest.raises(ValueError, match="z has 500 bars but the pair has 400"):
        _bt(pair, z_long, beta_long)
    with pytest.raises(ValueError, match="beta has 500 bars but the pair has 400"):
        _bt(pair, z, beta_long)


def test_short_healthy_array_names_healthy(setup):
    pair, z, beta = setup
    with pytest.raises(ValueError, match="healthy has 10 bars"):
        _bt(pair, z, beta, healthy=np.ones(10, dtype=bool))


def test_valid_slice_still_runs(setup):
    pair, z, beta = setup
    led = _bt(pair, z, beta, healthy=np.ones(N, dtype=bool), start=300, end=400)
    assert len(led) == 100
