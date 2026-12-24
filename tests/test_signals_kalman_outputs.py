"""Pins what signals_kalman hands back per bar.

z[t] is the PRE-update standardized innovation of bar t and beta[t] is the
POSTERIOR hedge ratio of the same bar, which the ledger sizes the next open
with ('posterior beta per bar (for sizing at NEXT open)', kalman/ledger.py).
Returning the prior instead would size every Kalman trade with a hedge ratio
one bar staler, and no test, the walk-forward ones included, told them apart.
"""

from __future__ import annotations

import numpy as np

from kalman.data import synthetic_pair
from kalman.research import signals_kalman


def _run():
    pair, _ = synthetic_pair(n=300, seed=3)
    y = pair.p1["Close"].to_numpy(float).copy()
    x = pair.p2["Close"].to_numpy(float)
    y[250] = np.nan                                  # one missing observation
    z, beta, recs = signals_kalman(y, x, 1e-5, 1e-6, 0.05, 200)
    return z, beta, recs


def test_one_record_per_bar_and_z_is_each_bars_pre_update_innovation():
    z, beta, recs = _run()
    assert len(recs) == len(z) == len(beta) == 300
    observed = [t for t, rec in enumerate(recs) if rec.observed]
    assert observed == [t for t in range(300) if t != 250]
    for t in observed:
        assert z[t] == recs[t].z
    assert recs[250].observed is False and recs[250].z is None
    assert np.isnan(z[250])


def test_beta_is_the_same_bars_posterior_not_its_prior():
    _, beta, recs = _run()
    for t, rec in enumerate(recs):
        assert beta[t] == rec.x_post[0]
    # the fixture can tell the two apart: the update moves beta on every observed bar
    moved = [t for t, rec in enumerate(recs) if beta[t] != rec.x_prior[0]]
    assert moved == [t for t in range(300) if t != 250]
    assert len(moved) == 299


def test_a_missing_bar_carries_the_previous_posterior_forward():
    _, beta, recs = _run()
    # predict-only step with F = I: the posterior is the prior is the last posterior
    assert beta[250] == beta[249]
    assert beta[250] == recs[250].x_prior[0]
