"""evaluate() refuses float windows, a float min_train, and a grid with one bad entry.

_validate_controls (app/services/evaluation.py) requires integer windows and an
integer min_train, and checks EVERY grid entry. The existing tests use
one-element grids and bools, so three mutants survived the whole suite:
dropping the integer check on windows, turning `any` into `all` (a bad window
among good ones is then accepted), and dropping the integer check on min_train.
These tests go through evaluate() with a float that is in range (10.0, 60.0)
and with grids whose bad entry sits beside a good one, in either position.

Offline and deterministic: a seeded 400-day Close frame; every call is refused
before any walk runs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

WINDOWS_MESSAGE = "grid_windows must contain integers >= 2"
MIN_TRAIN_MESSAGE = "min_train must be an integer >= 2"
GRID_K_MESSAGE = "grid_k must contain finite nonnegative values"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def test_the_frame_and_the_valid_neighbours_of_every_refused_value_are_accepted():
    rep = evaluate(_frame(), grid_windows=(10, 2), grid_k=(0.5, 0.0), min_train=60)

    assert rep.test_size > 0


@pytest.mark.parametrize("grid_windows", [(10.0,), (np.float64(10),), (10, 20.0)])
def test_a_float_window_is_refused_even_when_its_value_is_a_whole_number(grid_windows):
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=grid_windows)


@pytest.mark.parametrize("grid_windows", [(10, 1), (1, 10), (10, 20, 0)])
def test_one_window_below_two_among_good_ones_refuses_the_whole_grid(grid_windows):
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=grid_windows)


@pytest.mark.parametrize("min_train", [60.0, np.float64(60)])
def test_a_float_min_train_is_refused_even_when_its_value_is_a_whole_number(min_train):
    with pytest.raises(ValueError, match=MIN_TRAIN_MESSAGE):
        evaluate(_frame(), min_train=min_train)


@pytest.mark.parametrize("grid_k", [
    (0.5, -1.0), (-1.0, 0.5), (0.5, float("nan")), (float("nan"), 0.5),
])
def test_one_negative_or_nan_k_among_good_ones_refuses_the_whole_grid(grid_k):
    with pytest.raises(ValueError, match=GRID_K_MESSAGE):
        evaluate(_frame(), grid_k=grid_k)
