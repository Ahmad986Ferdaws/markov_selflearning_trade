"""PairFilter.diffuse and PairFilter.from_ols keep the AdaptiveQ they are given.

Both factories forward `adaptive=` to the constructor. signals_kalman builds
its filter through from_ols with the caller's AdaptiveQ, so a factory that
dropped the argument would make every 'adaptive' candidate the plain filter
and the adaptive-versus-fixed comparison would compare a thing with itself;
no test noticed either factory losing it.

The effect is read off P_prior (the predicted covariance, P + m * Q), not the
posterior, so nothing here depends on the gain arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import AdaptiveQ, PairFilter

_RNG = np.random.default_rng(7)
P2_TRAIN = 50 + np.cumsum(_RNG.normal(0, 0.5, 80))
Y_TRAIN = 3 + 1.2 * P2_TRAIN + _RNG.normal(0, 0.3, 80)
LOUD = np.array([0.05, -0.06] * 10)       # 20 lagged returns, far louder than sigma_ref
Q = np.diag([1e-4, 1e-4])


def _diffuse(adaptive):
    return PairFilter.diffuse(1e-4, 1e-4, 0.1, adaptive=adaptive)


def _from_ols(adaptive):
    return PairFilter.from_ols(Y_TRAIN, P2_TRAIN, 1e-4, 1e-4, 0.1, adaptive=adaptive)


FACTORIES = pytest.mark.parametrize("factory", [_diffuse, _from_ols], ids=["diffuse", "from_ols"])


def _adaptive() -> AdaptiveQ:
    return AdaptiveQ(sigma_ref=0.01, m_max=4.0, window=20)


@FACTORIES
def test_the_factory_keeps_the_adaptive_q_object_it_was_given(factory):
    adaptive = _adaptive()

    assert factory(adaptive).adaptive is adaptive
    assert factory(None).adaptive is None


@FACTORIES
def test_the_adaptive_filter_scales_q_in_its_first_predict_step(factory):
    adaptive = _adaptive()
    assert adaptive.multiplier(LOUD) == 4.0
    plain, scaled = factory(None), factory(adaptive)
    p_before = plain.P.copy()
    np.testing.assert_array_equal(scaled.P, p_before)

    plain_step = plain.step(60.0, 50.0, past_returns=LOUD)
    scaled_step = scaled.step(60.0, 50.0, past_returns=LOUD)

    np.testing.assert_allclose(plain_step.P_prior, p_before + Q, rtol=0, atol=1e-15)
    np.testing.assert_allclose(scaled_step.P_prior, p_before + 4 * Q, rtol=0, atol=1e-15)
    assert scaled_step.innovation_var > plain_step.innovation_var
