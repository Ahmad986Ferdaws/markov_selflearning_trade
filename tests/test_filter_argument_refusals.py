"""Pins two refusals in kalman/core.py that no other test reaches.

run_pair_filter rejects legs of different length before the filter takes a
step, and a noise variance given as an int too large for a float is reported
as 'must be finite' (ValueError) rather than escaping as OverflowError.
Disabling the length check, or catching only ValueError around float(), passed
the whole suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter, TrendFilter, run_pair_filter


def test_run_pair_filter_refuses_legs_of_different_length_before_any_step():
    f = PairFilter.diffuse(1e-5, 1e-6, 0.05)
    with pytest.raises(ValueError, match="^y and p2 must align$"):
        run_pair_filter(np.ones(3), np.ones(4), f)
    # no step was taken: the state is still the diffuse prior and the next
    # record is the filter's first
    np.testing.assert_array_equal(f.x, np.zeros(2))
    np.testing.assert_array_equal(f.P, np.diag([10.0, 10.0]))
    recs = run_pair_filter(np.ones(2), np.ones(2), f)
    assert [rec.t for rec in recs] == [0, 1]


def test_pair_filter_reports_an_int_too_large_for_float_as_not_finite():
    with pytest.raises(ValueError, match="q_beta must be finite"):
        PairFilter.diffuse(10**400, 1e-4, 0.1)


def test_trend_filter_reports_an_int_too_large_for_float_as_not_finite():
    with pytest.raises(ValueError, match="must be finite"):
        TrendFilter(10**400, 1e-4, 0.1)
