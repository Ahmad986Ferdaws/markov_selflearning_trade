"""train_loglik's `init`: validated, and its default pinned at n // 5.

`init` is the length of the prefix the OLS prior is fitted on; only bars from
`init` onward are scored. A negative value used to wrap: init=-5 fitted the
prior on y[:-5] and scored the last 5 bars, returning a finite likelihood for
a split nobody asked for. A float died with a TypeError from the slice and
True reached from_ols as a 1-bar prefix. All three are now a ValueError
naming the argument.

The default prefix, max(60, n // 5), had no pin that could tell it from
max(60, n // 4): the existing tests use 70- to 100-bar windows where both
give 60. calibrate keeps its own copy of the rule to size its error message,
so the two must not drift apart.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.research import train_loglik

REFUSED = "train_loglik: init must be a non-negative int, got"
Q_BETA, Q_ALPHA, R = 1e-5, 1e-6, 0.05


@pytest.fixture(scope="module")
def legs() -> tuple[np.ndarray, np.ndarray]:
    pair, _ = synthetic_pair(n=400, seed=3)
    return (pair.p1["Close"].to_numpy(float), pair.p2["Close"].to_numpy(float))


@pytest.mark.parametrize("init, shown", [(-5, "-5"), (-1, "-1"), (60.0, "60.0"),
                                         (True, "True"), ("80", "'80'")])
def test_an_init_that_is_not_a_non_negative_int_is_refused_by_name(legs, init, shown):
    y, x = legs
    with pytest.raises(ValueError, match=f"{REFUSED} {shown}"):
        train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=init)


def test_the_default_prefix_is_a_fifth_of_the_window(legs):
    y, x = legs
    assert len(y) // 5 == 80
    default = train_loglik(y, x, Q_BETA, Q_ALPHA, R)
    assert math.isfinite(default)
    assert default == train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=80)
    assert default != train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=100)    # n // 4
    assert default != train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=60)     # the floor


def test_a_numpy_integer_init_matches_the_plain_int(legs):
    y, x = legs
    assert (train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=np.int64(80))
            == train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=80))


def test_the_other_init_outcomes_are_unchanged(legs):
    y, x = legs
    # leaving 10 or fewer bars to score is still "no likelihood", not an error
    assert train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=390) == -np.inf
    assert train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=389) > -np.inf
    # a prefix too short for an OLS prior still raises from_ols's own message
    for init in (0, 2):
        with pytest.raises(ValueError, match="need at least 3 training bars"):
            train_loglik(y, x, Q_BETA, Q_ALPHA, R, init=init)
