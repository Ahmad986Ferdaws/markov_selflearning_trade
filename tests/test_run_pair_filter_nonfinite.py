"""run_pair_filter: NaN / None is a missing bar, an infinite value is an error.

kalman/core.py's numerical contract says a missing observation is a
predict-only step and 'a non-finite input raises'. PairFilter.step(inf, ...)
does raise, but the batch wrapper turned +/-inf into a missing bar and
returned a record with observed=False, hiding a corrupt input.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter, run_pair_filter


def _filter() -> PairFilter:
    return PairFilter.diffuse(1e-5, 1e-6, 0.05)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_an_infinite_observation_raises_instead_of_being_skipped(bad):
    with pytest.raises(ValueError, match="y must be finite"):
        run_pair_filter(np.array([1.0, bad, 2.0]), np.ones(3), _filter())


def test_batch_and_step_agree_that_infinity_is_an_error():
    with pytest.raises(ValueError, match="y must be finite"):
        _filter().step(float("inf"), 1.0)


def test_a_nan_observation_is_still_a_flagged_predict_only_step():
    recs = run_pair_filter(np.array([1.0, np.nan, 2.0]), np.ones(3), _filter())
    assert [r.observed for r in recs] == [True, False, True]
    assert recs[1].innovation is None
    np.testing.assert_array_equal(recs[1].x_post, recs[1].x_prior)


def test_a_none_observation_in_a_list_is_still_a_flagged_predict_only_step():
    recs = run_pair_filter([1.0, None, 2.0], np.ones(3), _filter())
    assert [r.observed for r in recs] == [True, False, True]
