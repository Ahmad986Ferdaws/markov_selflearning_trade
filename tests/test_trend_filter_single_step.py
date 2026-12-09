"""One TrendFilter step, computed by hand (kalman/core.py).

The measurement update of the local-linear-trend filter is otherwise covered
only by a recovered-velocity tolerance and a trace comparison, which let large
changes through (a halved gain, an observation matrix that also reads the
velocity). This file pins it on numbers small enough to check on paper:

    x = [level 1, velocity 2], P = I, q_level = 0.5, q_vel = 0.25, R = 2
    one bar of dt = 2 with observation y = 8
    F = [[1, 2], [0, 1]],  H = [1, 0]
    x_prior = F x                = [5, 2]
    P_prior = F P F' + Q(dt = 2) = [[5, 2], [2, 1]] + [[5/3, 1/2], [1/2, 1/2]]
                                 = [[20/3, 5/2], [5/2, 3/2]]
    e       = 8 - 5              = 3
    S       = 20/3 + R           = 26/3
    z       = 3 / sqrt(26/3)
    K       = P_prior H / S      = [20/3, 5/2] / (26/3)
    x_post  = x_prior + K e
    P_post  = P_prior - K K' S   = [[20/13, 15/26], [15/26, 81/104]]
    NIS     = e^2 / S            = 9 / (26/3)
    loglik  = log N(8; mean 5, variance 26/3)

Also pinned: a missing bar is predict-only (flagged unobserved, no innovation
fields) yet still advances the state by velocity * dt, and the default prior is
P = diag(10, 1). tests/test_trend_filter_process_noise.py owns Q(dt) itself, so
P_prior is asserted here only as a whole.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from kalman.core import TrendFilter

EXACT = 1e-12
S = 26.0 / 3.0
X_PRIOR = np.array([5.0, 2.0])
P_PRIOR = np.array([[20.0 / 3.0, 2.5], [2.5, 1.5]])
GAIN = np.array([(20.0 / 3.0) / S, 2.5 / S])


def _filter() -> TrendFilter:
    return TrendFilter(q_level=0.5, q_vel=0.25, r=2.0, x0=np.array([1.0, 2.0]), P0=np.eye(2))


def test_the_prediction_moves_the_level_by_velocity_times_dt():
    rec = _filter().step(8.0, dt=2.0)

    assert rec.observed is True
    assert rec.x_prior == pytest.approx(X_PRIOR, rel=EXACT)
    assert rec.P_prior == pytest.approx(P_PRIOR, rel=EXACT)


def test_only_the_level_is_observed_and_its_variance_includes_the_measurement_noise():
    rec = _filter().step(8.0, dt=2.0)

    assert rec.innovation == pytest.approx(3.0, rel=EXACT)
    assert rec.innovation_var == pytest.approx(20.0 / 3.0 + 2.0, rel=EXACT)
    assert rec.innovation_var == pytest.approx(S, rel=EXACT)


def test_the_standardized_innovation_and_nis_match_the_hand_computation():
    rec = _filter().step(8.0, dt=2.0)

    assert rec.z == pytest.approx(3.0 / math.sqrt(S), rel=EXACT)
    assert rec.nis == pytest.approx(9.0 / S, rel=EXACT)


def test_the_gain_and_the_posterior_state_match_the_hand_computation():
    t = _filter()
    rec = t.step(8.0, dt=2.0)

    assert rec.gain == pytest.approx(GAIN, rel=EXACT)
    assert rec.x_post == pytest.approx(X_PRIOR + GAIN * 3.0, rel=EXACT)
    assert t.x == pytest.approx(X_PRIOR + GAIN * 3.0, rel=EXACT)


def test_the_posterior_covariance_matches_the_hand_computation():
    t = _filter()
    rec = t.step(8.0, dt=2.0)
    p_post = np.array([[20.0 / 13.0, 15.0 / 26.0], [15.0 / 26.0, 81.0 / 104.0]])

    assert GAIN == pytest.approx([10.0 / 13.0, 15.0 / 52.0], rel=EXACT)
    # the Joseph update reduces to the standard form P_prior - K K' S
    assert p_post == pytest.approx(P_PRIOR - np.outer(GAIN, GAIN) * S, rel=EXACT)
    assert rec.P_post == pytest.approx(p_post, rel=EXACT)
    assert t.P == pytest.approx(p_post, rel=EXACT)


def test_the_log_likelihood_is_the_gaussian_predictive_density_of_the_observation():
    rec = _filter().step(8.0, dt=2.0)

    assert rec.loglik == pytest.approx(stats.norm.logpdf(8.0, 5.0, math.sqrt(S)), rel=EXACT)


def test_a_missing_bar_is_predict_only_but_still_advances_the_state():
    t = _filter()
    m = t.step(None, dt=2.0)

    assert m.observed is False
    assert m.z is None and m.nis is None and m.loglik is None
    assert m.gain is None and m.innovation is None
    assert m.x_post == pytest.approx(X_PRIOR, rel=EXACT)
    assert t.x == pytest.approx(X_PRIOR, rel=EXACT)      # level moved by velocity * dt
    assert m.P_post == pytest.approx(P_PRIOR, rel=EXACT)


def test_the_default_prior_is_ten_on_the_level_and_one_on_the_velocity():
    t = TrendFilter(0.5, 0.25, 2.0)

    assert t.x.tolist() == [0.0, 0.0]
    assert t.P.tolist() == [[10.0, 0.0], [0.0, 1.0]]
