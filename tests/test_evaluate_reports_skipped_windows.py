"""evaluate() lists the grid windows it could not consider.

evaluate() (app/services/evaluation.py) skips a window longer than the history,
and a window whose warm-up leaves no train prediction drops out of the
selection without a word. With EVAL_GRID_WINDOWS=10,20,3000 the report then
selects from a smaller grid than the one configured and never says so. The
report now carries "Grid window(s) ... produced no train prediction and were
not considered in the selection."

Offline and deterministic: a seeded 201-bar walk (200 returns). With the
default train_frac of 0.7 the split is 140, so a 180-day window has no label
inside the train region, and 5000 is longer than the history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.evaluation import evaluate

GATE_PREFIX = "Grid window(s) "


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 201)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=201))


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(GATE_PREFIX)]


def test_a_window_past_the_train_region_and_one_past_the_history_are_both_listed():
    rep = evaluate(_frame(), grid_windows=(10, 180, 5000))

    assert rep.chosen_window == 10
    assert _gate_hits(rep) == [
        "Grid window(s) 180, 5000 produced no train prediction and were not considered "
        "in the selection."
    ]


def test_the_list_is_sorted_and_names_each_window_once():
    rep = evaluate(_frame(), grid_windows=(5000, 10, 180, 5000, 180), grid_k=(0.5,))

    assert rep.chosen_window == 10
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Grid window(s) 180, 5000 produced no train prediction")


def test_a_grid_whose_windows_all_competed_is_not_flagged():
    rep = evaluate(_frame(), grid_windows=(10, 20, 30))

    assert _gate_hits(rep) == []
