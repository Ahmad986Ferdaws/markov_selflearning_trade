"""evaluate() stores a NumPy grid_k value as a plain Python number.

_validate_controls (app/services/evaluation.py) accepts np.integer and
np.floating for k, but DailyReport.chosen_k kept the NumPy type, and
json.dumps(asdict(report)) then raised "Object of type float32 is not JSON
serializable": save_run_record failed after the whole evaluation had run.
evaluate() now converts NumPy scalars in grid_k with .item(), beside the same
conversion for grid_windows and min_train. Python ints and floats are kept as
given, so a recorded k of 1 does not turn into 1.0.

Offline and deterministic: a seeded 400-bar walk; records go to tmp_path.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from app.services.data_cache import save_run_record
from app.services.evaluation import evaluate


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


@pytest.mark.parametrize("k, plain_type, plain_value", [
    (np.float32(0.5), float, 0.5),
    (np.float64(0.5), float, 0.5),
    (np.int64(1), int, 1),
])
def test_a_numpy_k_is_stored_as_a_plain_number_and_the_record_can_be_saved(
        k, plain_type, plain_value, tmp_path):
    rep = evaluate(_frame(), grid_windows=(10,), grid_k=(k,))

    assert type(rep.chosen_k) is plain_type
    assert rep.chosen_k == plain_value
    path = save_run_record(rep, tmp_path)
    assert path.is_file()
    assert json.loads(path.read_text())["chosen_k"] == plain_value


def test_a_python_int_k_stays_an_int():
    rep = evaluate(_frame(), grid_windows=(10,), grid_k=(1,))

    assert type(rep.chosen_k) is int
    assert rep.chosen_k == 1


def test_a_python_float_k_stays_the_float_it_was():
    rep = evaluate(_frame(), grid_windows=(10,), grid_k=(0.35,))

    assert type(rep.chosen_k) is float
    assert rep.chosen_k == 0.35
