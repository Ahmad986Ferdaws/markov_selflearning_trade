"""A step refused at its posterior covariance leaves the whole state alone.

Both filters assigned the updated mean before the posterior covariance had
passed `_symmetrize`, which can refuse it ("non-finite value reached the
filter: covariance", "covariance lost positive semidefiniteness"). Such a step
left a new x beside the old P and the old counter. The update is now computed
into locals and x, P and the counter are committed together.
tests/test_filter_rejected_step_counter.py pins the earlier rejection points.
"""

from __future__ import annotations

import numpy as np
import pytest

import kalman.core as core
from kalman.core import PairFilter, TrendFilter


def _pair() -> PairFilter:
    return PairFilter(1e-5, 1e-6, 0.05)


def _trend() -> TrendFilter:
    return TrendFilter(1e-4, 1e-5, 0.25)


def _refuse_the_posterior(monkeypatch) -> None:
    """Make the second `_symmetrize` call of a step (the posterior) raise."""
    real = core._symmetrize
    calls = {"n": 0}

    def wrapper(P, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("covariance lost positive semidefiniteness: min eig -1.000e+00")
        return real(P, **kwargs)

    monkeypatch.setattr(core, "_symmetrize", wrapper)


@pytest.mark.parametrize("make", [_pair, _trend], ids=["pair", "trend"])
def test_a_step_refused_at_the_posterior_covariance_changes_nothing(make, monkeypatch):
    f = make()
    assert f.step(1.0, 1.0).t == 0
    x_before, P_before, t_before = f.x.copy(), f.P.copy(), f._t

    with monkeypatch.context() as patch:
        _refuse_the_posterior(patch)
        with pytest.raises(ValueError, match="covariance lost positive semidefiniteness"):
            f.step(1.3, 1.0)

    np.testing.assert_array_equal(f.x, x_before)
    np.testing.assert_array_equal(f.P, P_before)
    assert f._t == t_before

    rec = f.step(1.3, 1.0)                 # the real _symmetrize is back
    assert rec.observed is True
    assert rec.t == 1


@pytest.mark.parametrize("make", [_pair, _trend], ids=["pair", "trend"])
def test_the_step_after_a_refused_one_equals_the_step_of_an_untouched_twin(make, monkeypatch):
    f, twin = make(), make()
    f.step(1.0, 1.0)
    twin.step(1.0, 1.0)

    with monkeypatch.context() as patch:
        _refuse_the_posterior(patch)
        with pytest.raises(ValueError):
            f.step(1.3, 1.0)

    rec, expected = f.step(1.3, 1.0), twin.step(1.3, 1.0)
    assert rec.t == expected.t == 1
    np.testing.assert_array_equal(rec.x_post, expected.x_post)
    np.testing.assert_array_equal(rec.P_post, expected.P_post)


# x_post of the first three steps, taken from main before the change.
PAIR_X_POST = [
    [0.4987533423298371, 0.49875289345227786],
    [0.5018181350737145, 0.4969215170546803],
    [0.5041618100575299, 0.49493030172229857],
]
TREND_X_POST = [
    [0.9777779818911293, 0.088888516875845],
    [1.0197693238123757, 0.05241579494821351],
    [1.0319776915902883, 0.029835112029802255],
]


def _joseph_update(x_prior, P_prior, H, y, R):
    """The accepted update, written out once more in the filter's own order."""
    e = float(y - H @ x_prior)
    S = float(H @ P_prior @ H + R)
    K = (P_prior @ H) / S
    IKH = np.eye(2) - np.outer(K, H)
    return x_prior + K * e, core._symmetrize(IKH @ P_prior @ IKH.T + np.outer(K, K) * R)


def test_an_ordinary_pair_run_gives_the_same_records_as_before():
    f = _pair()
    recs = [f.step(1.0 + 0.01 * i, 1.0 + 0.02 * i) for i in range(50)]
    assert [r.t for r in recs] == list(range(50))
    for rec, pinned in zip(recs[:3], PAIR_X_POST):
        assert rec.x_post.tolist() == pytest.approx(pinned, rel=1e-12, abs=0.0)
    for i, rec in enumerate(recs):
        x_post, P_post = _joseph_update(rec.x_prior, rec.P_prior,
                                        np.array([1.0 + 0.02 * i, 1.0]), 1.0 + 0.01 * i, f.R)
        np.testing.assert_array_equal(rec.x_post, x_post)
        np.testing.assert_array_equal(rec.P_post, P_post)
    np.testing.assert_array_equal(f.x, recs[-1].x_post)
    np.testing.assert_array_equal(f.P, recs[-1].P_post)


def test_an_ordinary_trend_run_gives_the_same_records_as_before():
    f = _trend()
    recs = [f.step(1.0 + 0.01 * i, 1.0) for i in range(50)]
    assert [r.t for r in recs] == list(range(50))
    for rec, pinned in zip(recs[:3], TREND_X_POST):
        assert rec.x_post.tolist() == pytest.approx(pinned, rel=1e-12, abs=0.0)
    for i, rec in enumerate(recs):
        x_post, P_post = _joseph_update(rec.x_prior, rec.P_prior,
                                        np.array([1.0, 0.0]), 1.0 + 0.01 * i, f.R)
        np.testing.assert_array_equal(rec.x_post, x_post)
        np.testing.assert_array_equal(rec.P_post, P_post)
    np.testing.assert_array_equal(f.x, recs[-1].x_post)
    np.testing.assert_array_equal(f.P, recs[-1].P_post)
