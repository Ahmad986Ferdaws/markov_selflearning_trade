"""A step that is rejected after its arguments validated does not use up a number.

Both filters incremented their step counter before doing the work. A step
refused later (the innovation variance is not finite and positive, or the
predicted covariance is not finite) left x and P untouched but had already
advanced the counter, so every later record's `t` was one too high.
tests/test_filter_input_contract.py pins the same rule for argument errors.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter, TrendFilter

# The rejected steps below are provoked with 1e200 and 1e308. Depending on the
# BLAS numpy was built with, the products overflow inside matmul with a
# RuntimeWarning (Linux CI) or silently (macOS) before the filter's own check
# refuses the step; the suite turns warnings into errors, so allow that one.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")


def _rejected_pair_filter() -> tuple[PairFilter, np.ndarray, np.ndarray]:
    f = PairFilter(1e-5, 1e-6, 0.05)
    x_before, P_before = f.x.copy(), f.P.copy()
    with pytest.raises(ValueError, match=r"^innovation variance not positive: S=inf$"):
        f.step(1.0, 1e200)
    return f, x_before, P_before


def test_a_rejected_innovation_variance_leaves_the_pair_filter_state_untouched():
    f, x_before, P_before = _rejected_pair_filter()
    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.P, P_before)


def test_the_update_after_a_rejected_pair_step_is_record_zero():
    f, _, _ = _rejected_pair_filter()
    rec = f.step(1.0, 1.0)
    assert rec.observed is True
    assert rec.t == 0
    assert f.step(1.0, 1.0).t == 1


def test_a_predict_only_step_after_a_rejected_pair_step_is_record_zero():
    f, _, _ = _rejected_pair_filter()
    rec = f.step(None, 1.0)
    assert rec.observed is False
    assert rec.t == 0
    assert f.step(1.0, 1.0).t == 1


def test_a_rejection_in_the_middle_of_a_run_does_not_leave_a_gap():
    f = PairFilter(1e-5, 1e-6, 0.05)
    assert [f.step(1.0, 1.0).t for _ in range(3)] == [0, 1, 2]
    with pytest.raises(ValueError, match="innovation variance not positive"):
        f.step(1.0, 1e200)
    assert f.step(1.0, 1.0).t == 3


def test_a_rejected_trend_step_does_not_advance_the_counter_either():
    f = TrendFilter(1e-4, 1e-5, 0.25, P0=np.diag([1e308, 1e308]))
    x_before, P_before = f.x.copy(), f.P.copy()
    with pytest.raises(ValueError, match="non-finite value reached the filter: covariance"):
        f.step(1.0, dt=10.0)               # dt validates; the predicted covariance overflows
    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.P, P_before)
    assert f.step(None, dt=1e-3).t == 0


def test_a_normal_run_still_numbers_records_from_zero_for_both_filters():
    pair = PairFilter(1e-5, 1e-6, 0.05)
    ys = [1.0, None, 1.1, 1.2, None, 1.3]
    assert [pair.step(y, 1.0).t for y in ys] == [0, 1, 2, 3, 4, 5]

    trend = TrendFilter(1e-4, 1e-5, 0.25)
    assert [trend.step(y, dt=1.0).t for y in ys] == [0, 1, 2, 3, 4, 5]
