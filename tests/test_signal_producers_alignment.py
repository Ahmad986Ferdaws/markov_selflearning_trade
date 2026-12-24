"""The OLS signal producers refuse two legs of different length.

signals_rolling_ols and signals_ew_ols index both legs by position and size
their output from y alone: given a longer x they returned full-length
signals that silently paired y[t] with x[t] of a differently-dated leg, and
given a shorter x they died with an IndexError (static OLS with numpy's
broadcast error). calibrate and run_pair_filter already refuse misaligned
legs by name; the three producers now do the same before any fit. Aligned
input is unaffected.

run_pair_filter's own guard had no test reaching it and is pinned at the end.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter, run_pair_filter
from kalman.research import signals_ew_ols, signals_rolling_ols, signals_static_ols

N = 300

PRODUCERS = [
    ("signals_static_ols", lambda y, x: signals_static_ols(y, x, train_end=200)),
    ("signals_rolling_ols", lambda y, x: signals_rolling_ols(y, x)),
    ("signals_ew_ols", lambda y, x: signals_ew_ols(y, x)),
]


def _legs(n_x: int = N) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0.0, 0.01, max(N, n_x))) + 4.0
    y = (2.0 * x + 1.0 + rng.normal(0.0, 0.01, len(x)))[:N]
    return y, x[:n_x]


@pytest.mark.parametrize("name, produce", PRODUCERS)
def test_a_longer_x_is_refused_instead_of_paired_by_position(name, produce):
    y, x = _legs(305)
    with pytest.raises(ValueError, match=f"{name}: y and x must align, got 300 and 305 bars"):
        produce(y, x)                      # rolling and EW used to return 300-bar signals


@pytest.mark.parametrize("name, produce", PRODUCERS)
def test_a_shorter_x_is_refused_by_name(name, produce):
    y, x = _legs(290)
    with pytest.raises(ValueError, match=f"{name}: y and x must align, got 300 and 290 bars"):
        produce(y, x)                      # was an IndexError or numpy's broadcast error


@pytest.mark.parametrize("name, produce", PRODUCERS)
def test_aligned_legs_still_produce_full_length_repeatable_signals(name, produce):
    y, x = _legs()
    z, beta = produce(y, x)
    z2, beta2 = produce(y.copy(), x.copy())
    assert len(z) == len(beta) == N
    assert np.array_equal(z, z2, equal_nan=True)
    assert np.array_equal(beta, beta2, equal_nan=True)
    assert np.isfinite(z[-1]) and np.isfinite(beta[-1])


def test_the_length_check_comes_before_the_window_checks():
    y, x = _legs(305)
    # each call also carries an argument its own check would refuse
    with pytest.raises(ValueError, match="signals_static_ols: y and x must align"):
        signals_static_ols(y, x, train_end=-5)
    with pytest.raises(ValueError, match="signals_rolling_ols: y and x must align"):
        signals_rolling_ols(y, x, window=1)
    with pytest.raises(ValueError, match="signals_ew_ols: y and x must align"):
        signals_ew_ols(y, x, lam=0.0)


def test_run_pair_filter_refuses_a_shorter_second_leg():
    y, x = _legs()
    f = PairFilter.from_ols(y[:100], x[:100], 1e-5, 1e-6, 1e-3)
    with pytest.raises(ValueError, match="y and p2 must align"):
        run_pair_filter(y, x[:290], f)


def test_run_pair_filter_refuses_a_shorter_first_leg():
    y, x = _legs()
    f = PairFilter.from_ols(y[:100], x[:100], 1e-5, 1e-6, 1e-3)
    with pytest.raises(ValueError, match="y and p2 must align"):
        run_pair_filter(y[:290], x, f)
