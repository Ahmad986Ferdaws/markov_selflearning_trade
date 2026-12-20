"""Exact edges of _validate_controls in app/services/evaluation.py.

tests/test_daily_input_contract.py shows, through evaluate(), that a bad
control is refused at all. These tests call the validator directly and sit on
each comparison: the value that is refused and the neighbouring value that
passes, with the refusal message pinned.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import _validate_controls, evaluate

DEFAULTS = dict(train_frac=0.7, grid_windows=(10,), grid_k=(0.5,),
                fee_pct=0.3, slippage_pct=0.5, min_train=60)


def check(**overrides):
    return _validate_controls(**{**DEFAULTS, **overrides})


# --- combined one-way cost: strictly below 100 percent -------------------------
def test_fee_and_slippage_summing_to_exactly_100_percent_are_refused():
    with pytest.raises(ValueError, match="combined one-way cost must be below 100 percent"):
        check(fee_pct=50, slippage_pct=50)


def test_fee_and_slippage_summing_to_just_under_100_percent_pass():
    assert check(fee_pct=49.999, slippage_pct=50) is None


def test_numpy_scalar_costs_pass():
    assert check(fee_pct=np.float32(0.3), slippage_pct=np.float32(0.5)) is None


# --- train_frac: the open interval (0, 1) ---------------------------------------
@pytest.mark.parametrize("train_frac", [0.0, 1.0])
def test_train_frac_at_either_end_of_the_interval_is_refused(train_frac):
    with pytest.raises(ValueError, match=r"train_frac must be finite and inside \(0, 1\)"):
        check(train_frac=train_frac)


@pytest.mark.parametrize("train_frac", [1e-9, 1 - 1e-9])
def test_train_frac_a_hair_inside_the_interval_passes(train_frac):
    assert check(train_frac=train_frac) is None


# --- min_train: an integer >= 2, bool excluded -----------------------------------
def test_min_train_of_two_passes():
    assert check(min_train=2) is None


@pytest.mark.parametrize("min_train", [1, True])
def test_min_train_of_one_or_a_bool_is_refused(min_train):
    with pytest.raises(ValueError, match="min_train must be an integer >= 2"):
        check(min_train=min_train)


# --- grid_windows: non-empty integers >= 2, bool excluded -------------------------
def test_grid_window_of_two_passes():
    assert check(grid_windows=(2,)) is None


@pytest.mark.parametrize("grid_windows", [(1,), (True,), ()])
def test_grid_window_of_one_a_bool_or_an_empty_grid_is_refused(grid_windows):
    with pytest.raises(ValueError, match="grid_windows must contain integers >= 2"):
        check(grid_windows=grid_windows)


# --- grid_k: finite and nonnegative, with -0.0 counting as zero -------------------
@pytest.mark.parametrize("grid_k", [(0.0,), (-0.0,)])
def test_grid_k_of_zero_passes_with_either_sign(grid_k):
    assert check(grid_k=grid_k) is None


@pytest.mark.parametrize("grid_k", [(-1e-9,), (float("nan"),)])
def test_grid_k_a_hair_negative_or_nan_is_refused(grid_k):
    with pytest.raises(ValueError, match="grid_k must contain finite nonnegative values"):
        check(grid_k=grid_k)


# --- grid windows longer than the history: refused by evaluate(), cause named ------
def _history_400() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


@pytest.mark.parametrize("window", [2**63, 10**6])
def test_a_grid_window_longer_than_the_returns_is_refused_with_the_cause_named(window):
    with pytest.raises(ValueError, match="longer than the 399 returns"):
        evaluate(_history_400(), grid_windows=(window,), grid_k=(0.5,))


def test_a_mixed_grid_skips_the_oversized_window_and_keeps_the_usable_one():
    history = _history_400()
    mixed = evaluate(history, grid_windows=(10, 2**63), grid_k=(0.5,))
    plain = evaluate(history, grid_windows=(10,), grid_k=(0.5,))
    assert mixed.chosen_window == 10
    # the skipped window is named in one extra warning; everything else is identical
    skipped = [w for w in mixed.warnings if w.startswith("Grid window(s) ")]
    assert skipped == [f"Grid window(s) {2**63} produced no train prediction and were not "
                       "considered in the selection."]
    mixed.warnings.remove(skipped[0])
    assert dataclasses.asdict(mixed) == dataclasses.asdict(plain)


def test_a_grid_window_equal_to_the_returns_is_not_refused_by_the_length_check():
    with pytest.raises(ValueError, match=r"No valid \(window, k\) configuration"):
        evaluate(_history_400(), grid_windows=(399,), grid_k=(0.5,))


# --- NumPy integers: accepted for windows and min_train, stored as Python int -----
def _numpy_walk_400() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def test_numpy_integer_windows_and_min_train_pass_the_validator():
    assert check(grid_windows=(np.int64(2), np.int32(10)), min_train=np.int64(2)) is None


def test_a_numpy_bool_window_is_still_refused():
    with pytest.raises(ValueError, match="grid_windows must contain integers >= 2"):
        check(grid_windows=(np.bool_(True),))


def test_numpy_integer_controls_give_the_same_report_with_python_int_fields():
    history = _numpy_walk_400()
    numpy_report = evaluate(history, grid_windows=(np.int64(10), np.int64(20)),
                            min_train=np.int64(60))
    python_report = evaluate(history, grid_windows=(10, 20), min_train=60)

    for field in dataclasses.fields(python_report):
        assert getattr(numpy_report, field.name) == getattr(python_report, field.name), field.name
    assert type(numpy_report.chosen_window) is int
    assert type(numpy_report.train_size) is int
    assert json.dumps(dataclasses.asdict(numpy_report)) == json.dumps(
        dataclasses.asdict(python_report))


# --- an int too large for a float is refused, not raised as OverflowError --------
def test_a_train_frac_too_large_for_a_float_is_refused():
    with pytest.raises(ValueError, match=r"train_frac must be finite and inside \(0, 1\)"):
        check(train_frac=10**400)


def test_a_fee_too_large_for_a_float_is_refused():
    with pytest.raises(ValueError, match="cost percentages must be finite and nonnegative"):
        check(fee_pct=10**400)
