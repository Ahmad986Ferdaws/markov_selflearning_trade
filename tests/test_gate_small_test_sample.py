"""evaluate() warns when the held-out test region holds fewer than 30 predictions.

evaluate() (app/services/evaluation.py) refuses only an empty test region, so a
train_frac close to 1 can leave a single test day: hit-rate 100.0%, a Sharpe
printed as 0.00, and no warning that the whole verdict rests on one day. A gate
now appends "Only N held-out test prediction(s) (<30)" for any n below 30.

Offline and deterministic: a seeded 400-bar walk (399 returns), so
split = int(399 * train_frac) and test_size = 398 - split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

GATE_PREFIX = "Only "
GATE_MARKER = "held-out test prediction(s) (<30)"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(GATE_PREFIX) and GATE_MARKER in w]


def test_a_single_test_day_is_flagged_as_a_small_sample():
    rep = evaluate(_frame(), train_frac=0.997)

    assert int(399 * 0.997) == 397
    assert rep.test_size == 1
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Only 1 held-out test prediction")


def test_a_test_region_of_thirty_one_days_is_not_flagged():
    rep = evaluate(_frame(), train_frac=0.92)

    assert rep.test_size >= 30
    assert _gate_hits(rep) == []


@pytest.mark.parametrize("train_frac, test_size, flagged", [
    (0.925, 29, True),     # split = int(399 * 0.925) = 369
    (0.9225, 30, False),   # split = int(399 * 0.9225) = 368
])
def test_the_gate_edge_is_twenty_nine_flagged_and_thirty_not(train_frac, test_size, flagged):
    rep = evaluate(_frame(), train_frac=train_frac)

    assert rep.test_size == test_size
    assert rep.accuracy.n == test_size
    hits = _gate_hits(rep)
    if flagged:
        assert len(hits) == 1
        assert hits[0].startswith(f"Only {test_size} held-out test prediction(s) (<30)")
    else:
        assert hits == []
