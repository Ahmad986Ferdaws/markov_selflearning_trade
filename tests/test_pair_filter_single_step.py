"""One PairFilter step, computed by hand (kalman/core.py).

The standardized pre-update innovation z = e / sqrt(S) is the trading signal of
the Kalman harness, and the rest of the suite only meets it through loose
statistical tolerances. This file pins its definition on numbers small enough
to check on paper:

    x = [1, 0], P = I, Q = diag(0.5, 0.25), R = 2, observation y = 5 at p2 = 2
    H = [2, 1]
    P_prior = P + Q            = diag(1.5, 1.25)
    e       = 5 - (2*1 + 0)    = 3
    S       = 4*1.5 + 1.25 + R = 9.25          (the measurement noise R is in S)
    z       = 3 / sqrt(9.25)
    K       = P_prior H / S    = [3, 1.25] / 9.25
    x_post  = x + K e          = [1 + 9/9.25, 3.75/9.25]
    NIS     = e^2 / S          = 9 / 9.25
    loglik  = log N(5; mean 2, variance 9.25)

Also pinned: the documented default prior (zero state, P = diag(10, 10)), the
diffuse constructor's prior_scale on BOTH diagonal entries, and the missing-bar
step, which is predict-only and must leave the filter holding the prior.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from kalman.core import PairFilter

EXACT = 1e-12
S = 9.25


def _filter() -> PairFilter:
    return PairFilter(q_beta=0.5, q_alpha=0.25, r=2.0, x0=np.array([1.0, 0.0]), P0=np.eye(2))


def test_the_prior_covariance_adds_the_separate_process_variances():
    rec = _filter().step(5.0, 2.0)

    assert rec.observed is True
    assert rec.x_prior == pytest.approx(np.array([1.0, 0.0]), rel=EXACT)
    assert rec.P_prior == pytest.approx(np.diag([1.5, 1.25]), rel=EXACT)


def test_the_innovation_variance_includes_the_measurement_noise():
    rec = _filter().step(5.0, 2.0)

    assert rec.innovation == pytest.approx(3.0, rel=EXACT)
    assert rec.innovation_var == pytest.approx(4 * 1.5 + 1.25 + 2.0, rel=EXACT)
    assert rec.innovation_var == pytest.approx(S, rel=EXACT)


def test_the_signal_is_the_innovation_over_the_square_root_of_its_variance():
    rec = _filter().step(5.0, 2.0)

    assert rec.z == pytest.approx(3.0 / math.sqrt(S), rel=EXACT)
    assert rec.nis == pytest.approx(9.0 / S, rel=EXACT)


def test_the_gain_and_the_posterior_state_match_the_hand_computation():
    f = _filter()
    rec = f.step(5.0, 2.0)

    assert rec.gain == pytest.approx(np.array([3.0 / S, 1.25 / S]), rel=EXACT)
    assert rec.x_post == pytest.approx(np.array([1.0 + 9.0 / S, 3.75 / S]), rel=EXACT)
    assert f.x == pytest.approx(rec.x_post, rel=EXACT)


def test_the_log_likelihood_is_the_gaussian_predictive_density_of_the_observation():
    rec = _filter().step(5.0, 2.0)

    assert rec.loglik == pytest.approx(stats.norm.logpdf(5.0, loc=2.0, scale=math.sqrt(S)),
                                       rel=EXACT)


def test_the_default_prior_is_a_zero_state_with_variance_ten_on_both_entries():
    f = PairFilter(0.5, 0.25, 2.0)

    assert f.x.tolist() == [0.0, 0.0]
    assert f.P.tolist() == [[10.0, 0.0], [0.0, 10.0]]


def test_the_diffuse_prior_scale_sets_both_diagonal_entries():
    f = PairFilter.diffuse(0.5, 0.25, 2.0, prior_scale=7.0)

    assert f.x.tolist() == [0.0, 0.0]
    assert f.P.tolist() == [[7.0, 0.0], [0.0, 7.0]]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), True])
def test_the_diffuse_prior_scale_must_be_a_positive_finite_real(bad):
    # 0.0 used to give P0 = 0 (a certain prior at the zero state) and -1.0 failed
    # later as 'covariance lost positive semidefiniteness' without naming it
    with pytest.raises(ValueError, match="prior_scale"):
        PairFilter.diffuse(0.5, 0.25, 2.0, prior_scale=bad)


def test_a_missing_bar_is_predict_only_and_leaves_the_filter_on_the_prior():
    f = _filter()
    rec = f.step(None, 2.0)

    assert rec.observed is False
    assert rec.x_post == pytest.approx(np.array([1.0, 0.0]), rel=EXACT)
    assert rec.P_post == pytest.approx(np.diag([1.5, 1.25]), rel=EXACT)
    assert f.P == pytest.approx(rec.P_post, rel=EXACT)
    assert f.P == pytest.approx(np.diag([1.5, 1.25]), rel=EXACT)
    assert (rec.innovation, rec.innovation_var, rec.z, rec.gain, rec.loglik, rec.nis) == (None,) * 6
