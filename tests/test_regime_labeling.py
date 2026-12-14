"""Boundary pins for the regime labelling rule and the transition estimator
in app/services/regime.py.

label_state is the single source of truth for bull/bear/sideways; every test
here sits on one of its comparisons (undefined input, zero dispersion, a mean
exactly at k*std). The estimator tests pin the documented uniform-row
fallback and the Chapman-Kolmogorov forecast.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.services.regime import (
    STATE_ORDER,
    STATE_TO_IDX,
    define_states,
    estimate_transition_matrix,
    forecast,
    label_state,
)


# --- label_state ---------------------------------------------------------------
@pytest.mark.parametrize("mean, std", [
    (math.nan, 0.01), (0.01, math.nan), (None, 0.01), (0.01, None),
])
def test_undefined_inputs_give_no_label(mean, std):
    assert label_state(mean, std) is None


@pytest.mark.parametrize("std", [0.0, -1e-9])
def test_zero_or_negative_dispersion_is_sideways_whatever_the_mean(std):
    assert label_state(0.5, std) == "sideways"
    assert label_state(-0.5, std) == "sideways"


def test_a_mean_exactly_at_k_times_std_is_sideways_on_both_sides():
    k, std = 0.5, 0.02
    assert label_state(k * std, std, k) == "sideways"
    assert label_state(-k * std, std, k) == "sideways"


def test_a_mean_a_hair_beyond_k_times_std_flips_the_label():
    k, std, eps = 0.5, 0.02, 1e-12
    assert label_state(k * std + eps, std, k) == "bull"
    assert label_state(-k * std - eps, std, k) == "bear"


# --- define_states -------------------------------------------------------------
def test_absolute_mode_uses_the_fixed_thresholds():
    idx = pd.date_range("2024-01-01", periods=12, freq="D")
    rets = pd.Series([0.03] * 4 + [-0.03] * 4 + [0.0] * 4, index=idx)
    states = define_states(rets, window=2, mode="absolute", bull_thresh=0.02, bear_thresh=-0.02)
    assert len(states) == 11                      # one warm-up bar dropped
    assert states.iloc[0] == "bull"
    assert states.iloc[-1] == "sideways"
    assert "bear" in set(states)


def _absolute_mode_returns() -> pd.Series:
    return pd.Series(np.random.default_rng(3).normal(0, 0.01, 300),
                     index=pd.date_range("2024-01-01", periods=300, freq="D"))


@pytest.mark.parametrize("bull, bear", [
    (-0.005, 0.005),               # inverted: bear would overwrite bull, no sideways day
    (math.nan, -0.005),            # NaN fails every mask: days silently dropped
    (0.005, math.nan),
    (0.01, 0.01),                  # equal: no sideways band at all
])
def test_absolute_mode_refuses_nan_or_inverted_thresholds(bull, bear):
    with pytest.raises(ValueError, match="finite thresholds with bear_thresh < bull_thresh"):
        define_states(_absolute_mode_returns(), window=5, mode="absolute",
                      bull_thresh=bull, bear_thresh=bear)


def test_absolute_mode_with_ordered_thresholds_labels_all_three_states():
    states = define_states(_absolute_mode_returns(), window=5, mode="absolute",
                           bull_thresh=0.005, bear_thresh=-0.005)
    assert set(states.unique()) == {"bull", "bear", "sideways"}


def test_zscore_mode_still_ignores_a_nan_threshold_with_only_a_warning(caplog):
    with caplog.at_level("WARNING", logger="app.services.regime"):
        states = define_states(_absolute_mode_returns(), window=5, bull_thresh=math.nan)
    assert len(states) == 296
    assert "IGNORED in zscore mode" in caplog.text


def test_zscore_mode_emits_exactly_one_label_per_bar_after_warmup():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2024-01-01", periods=100, freq="D")
    states = define_states(pd.Series(rng.normal(0, 0.02, 100), index=idx), window=10, k=0.5)
    assert len(states) == 91
    assert set(states.unique()) <= set(STATE_ORDER)


def test_a_constant_return_series_is_sideways_in_zscore_mode():
    """Zero rolling std -> sideways, never a division by zero or a NaN label."""
    rets = pd.Series(0.01, index=pd.date_range("2024-01-01", periods=30, freq="D"))
    states = define_states(rets, window=5, k=0.5)
    assert set(states.unique()) == {"sideways"}


@pytest.mark.parametrize("mode", ["ZSCORE", "bogus", ""])
def test_an_unknown_mode_is_refused_not_treated_as_absolute(mode):
    rets = pd.Series(np.random.default_rng(2).normal(0, 0.02, 60),
                     index=pd.date_range("2024-01-01", periods=60, freq="D"))
    with pytest.raises(ValueError, match="'zscore' or 'absolute'"):
        define_states(rets, mode=mode)


def test_both_known_modes_still_label():
    rets = pd.Series(np.random.default_rng(2).normal(0, 0.02, 60),
                     index=pd.date_range("2024-01-01", periods=60, freq="D"))
    for mode in ("zscore", "absolute"):
        states = define_states(rets, mode=mode)
        assert len(states) == 41
        assert set(states.unique()) <= set(STATE_ORDER)


# --- estimate_transition_matrix / forecast ---------------------------------------
def test_an_unseen_state_gets_the_documented_uniform_row():
    p = estimate_transition_matrix(pd.Series(["bull", "bull", "bull"]))
    np.testing.assert_allclose(p[STATE_TO_IDX["bull"]], [1.0, 0.0, 0.0])
    for state in ("bear", "sideways"):
        np.testing.assert_allclose(p[STATE_TO_IDX[state]], np.ones(3) / 3)


def test_labels_outside_the_state_set_are_skipped_not_counted():
    # both adjacent pairs touch the junk label, so nothing is counted at all
    p = estimate_transition_matrix(pd.Series(["bull", "junk", "bear"]))
    np.testing.assert_allclose(p, np.ones((3, 3)) / 3)


def test_a_two_step_forecast_is_the_squared_matrix_row():
    p = np.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]])
    two = forecast(p, "bear", n_steps=2)
    np.testing.assert_allclose(two, (p @ p)[STATE_TO_IDX["bear"]])
    assert two.sum() == pytest.approx(1.0)


def test_a_zero_step_forecast_is_the_current_state_itself():
    p = np.full((3, 3), 1 / 3)
    np.testing.assert_allclose(forecast(p, "sideways", n_steps=0), [0.0, 0.0, 1.0])


@pytest.mark.parametrize("n_steps", [-1, 1.5, True])
def test_a_negative_fractional_or_bool_step_count_is_refused(n_steps):
    # -1 would invert P and return negative "probabilities"; True would be one step
    p = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.3, 0.3, 0.4]])
    with pytest.raises(ValueError, match="non-negative integer"):
        forecast(p, "bull", n_steps)
