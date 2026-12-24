"""evaluate() takes a grid given as an array or a generator, not only a tuple.

_validate_controls (app/services/evaluation.py) truth-tests each grid, and an
ndarray with more than one element cannot be truth-tested: np.array([10, 20])
as grid_windows was refused with NumPy's "The truth value of an array ... is
ambiguous". A generator passed that test, was spent by the validation pass,
reached the walk as an empty grid and failed with "min() iterable argument is
empty". evaluate() now holds each grid as a tuple before validating it, so
both behave as the tuple with the same entries, and a grid that is not
iterable at all (a bare 20) gets the grid's own refusal, not a TypeError.

Offline and deterministic: the seeded 400-bar walk of
tests/test_evaluate_numpy_grid_k.py; records go to tmp_path.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.services.data_cache import save_run_record
from app.services.evaluation import evaluate

WINDOWS_MESSAGE = "grid_windows must contain integers >= 2"
GRID_K_MESSAGE = "grid_k must contain finite nonnegative values"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _picked(report) -> tuple:
    return report.chosen_window, report.chosen_k, report.accuracy


def test_an_array_of_windows_evaluates_as_the_tuple_with_the_same_entries():
    as_tuple = evaluate(_frame(), grid_windows=(10, 20))

    as_array = evaluate(_frame(), grid_windows=np.array([10, 20]))

    assert _picked(as_array) == _picked(as_tuple)
    assert type(as_array.chosen_window) is int


def test_an_array_of_k_gives_a_plain_float_and_a_record_that_saves(tmp_path):
    as_tuple = evaluate(_frame(), grid_k=(0.3, 0.5))

    as_array = evaluate(_frame(), grid_k=np.array([0.3, 0.5]))

    assert _picked(as_array) == _picked(as_tuple)
    assert type(as_array.chosen_k) is float
    path = save_run_record(as_array, tmp_path)
    assert json.loads(path.read_text())["chosen_k"] == as_tuple.chosen_k


def test_a_generator_of_windows_evaluates_as_the_tuple():
    as_tuple = evaluate(_frame(), grid_windows=(10, 20))

    as_generator = evaluate(_frame(), grid_windows=(w for w in (10, 20)))

    assert _picked(as_generator) == _picked(as_tuple)


def test_a_generator_of_k_evaluates_as_the_tuple():
    as_tuple = evaluate(_frame(), grid_k=(0.3, 0.5))

    as_generator = evaluate(_frame(), grid_k=(k for k in (0.3, 0.5)))

    assert _picked(as_generator) == _picked(as_tuple)


@pytest.mark.parametrize("empty", [np.array([]), iter(())], ids=["empty array", "empty iterator"])
def test_an_empty_array_or_iterator_of_windows_is_refused_as_an_empty_grid(empty):
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=empty)


@pytest.mark.parametrize("empty", [np.array([]), iter(())], ids=["empty array", "empty iterator"])
def test_an_empty_array_or_iterator_of_k_is_refused_as_an_empty_grid(empty):
    with pytest.raises(ValueError, match=GRID_K_MESSAGE):
        evaluate(_frame(), grid_k=empty)


def test_a_bare_int_for_grid_windows_gets_the_grid_message_not_a_type_error():
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=20)


def test_a_bare_float_for_grid_k_gets_the_grid_message_not_a_type_error():
    with pytest.raises(ValueError, match=GRID_K_MESSAGE):
        evaluate(_frame(), grid_k=0.5)


def test_none_and_a_string_are_still_refused_with_the_grid_message():
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=None)
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows="10,20")
    with pytest.raises(ValueError, match=GRID_K_MESSAGE):
        evaluate(_frame(), grid_k="0.5")


def test_an_array_of_float_windows_is_still_refused():
    with pytest.raises(ValueError, match=WINDOWS_MESSAGE):
        evaluate(_frame(), grid_windows=np.array([10.0, 20.0]))
