"""A predict-only step's record does not share memory with the filter's state.

On a missing observation both filters stored `x_prior` / `P_prior` as their new
state and returned the very same arrays as the record's priors, so an in-place
edit of a returned record rewrote the filter's state on exactly the bars with a
missing close. The observed branch already returns separate arrays. The record
now carries copies; the values are unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter, TrendFilter


def _pair() -> PairFilter:
    f = PairFilter.diffuse(1e-5, 1e-6, 0.05)
    f.step(1.0, 2.0)
    return f


def _trend() -> TrendFilter:
    return TrendFilter(1e-4, 1e-5, 0.25)


BOTH = pytest.mark.parametrize("make", [_pair, _trend], ids=["pair", "trend"])


@BOTH
def test_a_predict_only_record_holds_none_of_the_filters_state_arrays(make):
    f = make()
    rec = f.step(None, 2.0)

    assert rec.observed is False
    assert rec.x_prior is not f.x
    assert rec.P_prior is not f.P
    for array in (rec.x_prior, rec.P_prior, rec.x_post, rec.P_post):
        assert not np.shares_memory(array, f.x)
        assert not np.shares_memory(array, f.P)


@BOTH
def test_a_predict_only_record_still_reports_prior_equal_to_posterior(make):
    f = make()
    rec = f.step(None, 2.0)

    np.testing.assert_array_equal(rec.x_prior, rec.x_post)
    np.testing.assert_array_equal(rec.P_prior, rec.P_post)
    np.testing.assert_array_equal(rec.x_post, f.x)
    np.testing.assert_array_equal(rec.P_post, f.P)


@BOTH
def test_overwriting_a_predict_only_record_does_not_change_the_filter(make):
    f, twin = make(), make()
    rec = f.step(None, 2.0)
    twin.step(None, 2.0)
    x_before, P_before = f.x.copy(), f.P.copy()

    rec.x_prior[:] = 99.0
    rec.P_prior[:] = 99.0
    rec.x_post[:] = 99.0
    rec.P_post[:] = 99.0

    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.P, P_before)

    after, expected = f.step(1.1, 2.0), twin.step(1.1, 2.0)
    assert after.z == expected.z
    np.testing.assert_array_equal(after.x_post, expected.x_post)
    np.testing.assert_array_equal(after.P_post, expected.P_post)
