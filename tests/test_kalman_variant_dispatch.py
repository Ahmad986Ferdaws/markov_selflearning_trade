"""Which AdaptiveQ the walk-forward's two Kalman variants are built with.

_variant_signals (kalman/research.py) routes 'kalman_fixed' to signals_kalman
with no adaptive Q and 'kalman_adaptive' to signals_kalman with
AdaptiveQ(sigma_ref=sigma_ref) and every other field at its default. A
call-site override (window=40, gamma=2.0, another m_max) or an adaptive Q
handed to the fixed variant changed no test: tests/test_kalman_config_defaults.py
pins the dataclass defaults, tests/test_walk_forward_sigma_ref.py only the
sigma_ref value, and tests/test_ols_signal_producers.py the three OLS names.

A synthetic 600-bar pair is enough; the pinned 20-year walk-forward is not run.
"""

from __future__ import annotations

import numpy as np

import kalman.research as research
from kalman.core import AdaptiveQ
from kalman.data import synthetic_pair
from kalman.research import _variant_signals, signals_kalman

PAIR, _ = synthetic_pair(n=600, seed=4)
Y = np.log(PAIR.p1["Close"].to_numpy(float))
X = np.log(PAIR.p2["Close"].to_numpy(float))
TRAIN_END = 300
QB, QA, R = 1e-5, 1e-6, 1e-3
SR = float(np.std(np.diff(Y[:TRAIN_END]), ddof=1))


def _variant(name: str, sigma_ref: float = SR, **kwargs):
    return _variant_signals(name, Y, X, TRAIN_END, QB, QA, R, sigma_ref, **kwargs)


def _assert_same_stream(got, expected) -> None:
    np.testing.assert_array_equal(got[0], expected[0])      # z (NaN == NaN here)
    np.testing.assert_array_equal(got[1], expected[1])      # beta


def test_kalman_fixed_is_the_plain_filter_with_no_adaptive_q():
    z, beta, recs = _variant("kalman_fixed")

    _assert_same_stream((z, beta), signals_kalman(Y, X, QB, QA, R, TRAIN_END))
    assert len(recs) == 600


def test_kalman_adaptive_is_the_filter_with_a_default_adaptive_q_at_sigma_ref():
    z, beta, recs = _variant("kalman_adaptive")

    _assert_same_stream((z, beta), signals_kalman(Y, X, QB, QA, R, TRAIN_END,
                                                  adaptive=AdaptiveQ(sigma_ref=SR)))
    assert len(recs) == 600


def test_the_two_variants_are_not_the_same_stream():
    z_fixed, _, _ = _variant("kalman_fixed")
    z_adaptive, _, _ = _variant("kalman_adaptive")

    # observed 0.0165: the adaptive path is not silently the fixed one
    assert np.nanmax(np.abs(z_fixed - z_adaptive)) > 1e-3


def test_adaptive_q_is_built_once_from_sigma_ref_alone_and_never_for_the_fixed_variant(monkeypatch):
    seen: list[tuple[tuple, dict]] = []
    real = research.AdaptiveQ

    def recording_adaptive_q(*args, **kwargs):
        seen.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(research, "AdaptiveQ", recording_adaptive_q)

    _variant("kalman_adaptive")
    assert seen == [((), {"sigma_ref": SR})]        # no positional or keyword override

    seen.clear()
    _variant("kalman_fixed")
    assert seen == []


def test_a_small_sigma_ref_puts_the_multiplier_on_the_default_m_max_clip():
    # sigma_ref / 10 drives the vol ratio to the upper clip, so an m_max passed
    # at the call site would show up in the stream
    low = SR / 10
    z, beta, _ = _variant("kalman_adaptive", sigma_ref=low)
    reference = signals_kalman(Y, X, QB, QA, R, TRAIN_END, adaptive=AdaptiveQ(sigma_ref=low))

    _assert_same_stream((z, beta), reference)
    wider_clip = signals_kalman(Y, X, QB, QA, R, TRAIN_END,
                                adaptive=AdaptiveQ(sigma_ref=low, m_max=8.0))
    assert np.nanmax(np.abs(z - wider_clip[0])) > 0     # the clip is binding on this pair


def test_train_start_reaches_the_adaptive_filter():
    z, beta, _ = _variant("kalman_adaptive", train_start=100)

    _assert_same_stream((z, beta), signals_kalman(Y, X, QB, QA, R, TRAIN_END,
                                                  adaptive=AdaptiveQ(sigma_ref=SR),
                                                  train_start=100))
    z_from_zero, _, _ = _variant("kalman_adaptive")
    assert np.nanmax(np.abs(z - z_from_zero)) > 0
