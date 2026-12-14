"""Pins for WalkForwardConfig's field validation.

walk_forward's fold loop advances with `fold_start += wf.test`, so a zero or
negative test window would never terminate, and an empty entry/exit grid
would hit `wf.entry_exit_grid[0]` with an IndexError inside the first fold.
The dataclass now rejects both at construction. This file only constructs
configs; it never calls walk_forward with a bad one, because a regression
there would hang the suite rather than fail it.

tests/test_walk_forward_fold_layout.py and tests/test_kalman_report_zero_folds.py
pin the layouts that positive windows produce; the accepted shapes are
re-asserted here so the defaults cannot drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.research import WalkForwardConfig


@pytest.mark.parametrize("field, value", [
    ("test", 0),
    ("test", -1),
    ("validation", 0),
    ("train", 0),
])
def test_a_window_below_one_bar_is_rejected_by_name(field, value):
    with pytest.raises(ValueError, match=rf"WalkForwardConfig\.{field} must be an int >= 1"):
        WalkForwardConfig(**{field: value})


def test_a_bool_window_is_rejected_even_though_bool_is_an_int():
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.train must be an int >= 1"):
        WalkForwardConfig(train=True)


def test_a_float_window_is_rejected():
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.test must be an int >= 1"):
        WalkForwardConfig(test=250.0)


def test_an_empty_entry_exit_grid_is_rejected():
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.entry_exit_grid"):
        WalkForwardConfig(entry_exit_grid=())


def test_a_grid_cell_that_is_not_a_pair_is_rejected():
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.entry_exit_grid"):
        WalkForwardConfig(entry_exit_grid=((2.0, 0.5), (1.5,)))


@pytest.mark.parametrize("grid", [
    ((0.5, 2.0),),              # inverted: exit above entry
    ((2.0, 2.0),),              # no hysteresis band at all
    ((5.0, 0.5),),              # entry above StrategyConfig's default stop_z of 4.0
    ((float("nan"), 0.5),),
    (("2", 0.5),),
    ((2.0, 0.5), (0.5, 2.0)),   # a bad cell after a good one
])
def test_a_grid_cell_that_is_not_a_valid_entry_exit_pair_is_rejected_at_construction(grid):
    # it used to surface inside the fold loop, after qualification and calibration
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.entry_exit_grid cell .* "
                                         r"is not a valid \(entry_z, exit_z\)"):
        WalkForwardConfig(entry_exit_grid=grid)


def test_a_rejected_grid_cell_error_names_the_cell_and_the_reason():
    with pytest.raises(ValueError) as info:
        WalkForwardConfig(entry_exit_grid=((0.5, 2.0),))
    assert "(0.5, 2.0)" in str(info.value)
    assert "need 0 <= exit_z < entry_z <= stop_z" in str(info.value)


def test_the_default_config_constructs_unchanged():
    wf = WalkForwardConfig()
    assert (wf.train, wf.validation, wf.test) == (1000, 250, 250)
    assert wf.expanding is True
    assert wf.entry_exit_grid == ((1.5, 0.5), (2.0, 0.5), (2.5, 1.0))


def test_the_reduced_test_layout_constructs_unchanged():
    wf = WalkForwardConfig(train=400, validation=120, test=120)
    assert (wf.train, wf.validation, wf.test) == (400, 120, 120)
    floor = WalkForwardConfig(train=1, validation=3, test=3)              # the floor itself
    assert (floor.train, floor.validation, floor.test) == (1, 3, 3)


@pytest.mark.parametrize("sizes", [
    dict(validation=2),
    dict(test=2),
    dict(test=1),
    dict(validation=1),
])
def test_a_validation_or_test_window_too_short_to_score_is_rejected(sizes):
    # perf_metrics returns only {"n": n} below 3 bars; walk_forward used to
    # average the missing Sharpe as 0.0 and print a full report and verdict
    with pytest.raises(ValueError, match="at least 3 bars"):
        WalkForwardConfig(train=400, **sizes)


def test_numpy_int_windows_are_accepted_and_stored_as_plain_int():
    # StrategyConfig, AdaptiveQ.window and CostConfig.bars_per_year all take
    # np.int64, so a numpy-built grid must work here too
    wf = WalkForwardConfig(train=np.int64(1000), validation=np.int64(250), test=np.int64(250))
    assert (wf.train, wf.validation, wf.test) == (1000, 250, 250)
    assert all(type(v) is int for v in (wf.train, wf.validation, wf.test))


def test_a_numpy_bool_window_is_still_rejected():
    with pytest.raises(ValueError, match=r"WalkForwardConfig\.train must be an int >= 1"):
        WalkForwardConfig(train=np.True_)
