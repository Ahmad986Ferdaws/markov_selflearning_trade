"""Pins the adaptive-Q wiring at the filter, not at the multiplier.

AdaptiveQ.multiplier is a pure function of the returns it is handed, so the
structural lag lives in the callers: run_pair_filter must hand bar t the
returns ENDING AT t-1, and PairFilter.step / TrendFilter.step must actually
scale the process noise by the multiplier. Both are observable in the prior
covariance: P_prior_t = F P_post_{t-1} F' + Q_t, so the difference between a
bar's prior and the previous bar's (propagated) posterior IS that bar's Q.

tests/test_kalman_core.py::test_adaptive_q_lagged_and_bounded covers the
multiplier's bounds; tests/test_adaptive_q_edges.py and
tests/test_adaptive_q_nan_window.py cover its degenerate inputs.
"""

from __future__ import annotations

import numpy as np

from kalman.core import AdaptiveQ, PairFilter, TrendFilter, run_pair_filter

Y = np.array([10.0, 10.5, 9.5, 10.5, 10.0, 10.2, 9.9, 10.4])
P2 = np.ones(8)
RETS = np.diff(Y, prepend=Y[0])
Q_BASE = np.diag([0.5, 0.25])


def _adaptive() -> AdaptiveQ:
    return AdaptiveQ(sigma_ref=0.5, gamma=1.0, m_min=0.25, m_max=4.0, window=3)


def _pair_records(y: np.ndarray, ad: AdaptiveQ):
    return run_pair_filter(y, P2, PairFilter(0.5, 0.25, 2.0, adaptive=ad))


def test_pair_filter_process_noise_is_the_base_q_times_the_lagged_multiplier():
    ad = _adaptive()
    recs = _pair_records(Y, ad)
    for t in range(1, len(Y)):
        added = recs[t].P_prior - recs[t - 1].P_post          # F = I, so this is Q_t
        assert np.allclose(added, Q_BASE * ad.multiplier(RETS[:t]), rtol=0, atol=1e-12)


def test_the_multiplier_is_live_and_differs_from_the_one_that_sees_the_current_bar():
    ad = _adaptive()
    recs = _pair_records(Y, ad)
    live = []
    for t in range(3, len(Y)):
        lagged = ad.multiplier(RETS[:t])
        if ad.m_min < lagged < ad.m_max and lagged != 1.0 and lagged != ad.multiplier(RETS[:t + 1]):
            live.append(t)
            # the filter used the lagged value, and the leaky one would be visible
            added = recs[t].P_prior - recs[t - 1].P_post
            leaky = Q_BASE * ad.multiplier(RETS[:t + 1])
            assert not np.allclose(added, leaky, rtol=0, atol=1e-12)
    assert live                # otherwise the identity above holds trivially at mult == 1


def test_a_bars_own_observation_cannot_move_its_own_process_noise():
    ad = _adaptive()
    recs = _pair_records(Y, ad)
    y2 = Y.copy()
    y2[5] = 50.0
    recs2 = _pair_records(y2, ad)
    assert np.array_equal(recs2[5].P_prior, recs[5].P_prior)   # Q_5 saw returns up to bar 4 only
    assert not np.array_equal(recs2[6].P_prior, recs[6].P_prior)   # bar 6 is the first to see it


def test_trend_filter_process_noise_is_its_q_at_the_lagged_multiplier():
    ad = _adaptive()
    f = TrendFilter(0.5, 0.25, 2.0, adaptive=ad)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    recs = [f.step(float(Y[t]), dt=1.0, past_returns=RETS[:t]) for t in range(len(Y))]
    scaled = []
    for t in range(1, len(Y)):
        mult = ad.multiplier(RETS[:t])
        added = recs[t].P_prior - F @ recs[t - 1].P_post @ F.T
        assert np.allclose(added, f._Q(1.0, mult), rtol=0, atol=1e-12)
        if mult != 1.0:
            scaled.append(t)
            assert not np.allclose(added, f._Q(1.0, 1.0), rtol=0, atol=1e-12)
    assert scaled              # the adaptive branch was exercised, not just mult == 1
