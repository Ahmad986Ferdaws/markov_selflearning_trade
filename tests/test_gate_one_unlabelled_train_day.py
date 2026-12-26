"""The unlabelled-train-days gate fires when exactly one train day has no label.

tests/test_gate_unlabelled_train_days.py covers 439 unlabelled days (a 500-day
window) and none (the default grid), so `unlabelled > 0` in
app/services/evaluation.py could become `unlabelled > 1` with the suite green.
A 20-day window first labels return index 19: with min_train=18 one train day
is unlabelled, with min_train=19 none is.

Offline and deterministic: a seeded synthetic price series. No accuracy figure
is asserted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.evaluation import evaluate

GATE_MARKER = "train days could be labelled with window="


def _history() -> pd.DataFrame:
    closes = 100 * np.cumprod(1 + np.random.default_rng(3).normal(0.0005, 0.02, 301))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=301, freq="D"))


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if GATE_MARKER in w]


def test_one_unlabelled_train_day_is_reported():
    rep = evaluate(_history(), grid_windows=(20,), min_train=18)

    assert rep.chosen_window == 20
    assert rep.train_size == 192
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Only 191 of 192 train days could be labelled with window=20:")


def test_a_train_region_that_starts_at_the_first_labelled_day_is_not_flagged():
    rep = evaluate(_history(), grid_windows=(20,), min_train=19)

    assert rep.chosen_window == 20
    assert _gate_hits(rep) == []
