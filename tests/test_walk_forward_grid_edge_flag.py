"""A calibrated q_beta or r on the edge of its grid is flagged, fold by fold.

calibrate() maximises the training likelihood over a small predeclared grid.
When the argmax sits on the smallest or largest value of a grid column, the
likelihood was still rising at the boundary and the true optimum may lie
outside the grid. walk_forward used to drop the surface, so neither the
result dict nor the report said so. Each fold record now carries
`calibration_at_grid_edge` (the names among q_beta and r that sit on an
edge) and format_report adds one WARNING line when any fold is flagged.
No calibrated value and no metric changes.
"""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from kalman import research
from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import WalkForwardConfig, format_report, walk_forward

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

Q_BETAS = (1e-7, 1e-6, 1e-5, 1e-4)      # calibrate's default grids
RS = (1e-5, 1e-4, 1e-3, 1e-2)
WARNING = "WARNING: likelihood calibration chose a grid-edge value"


def _surface(q_betas=Q_BETAS, rs=RS) -> pd.DataFrame:
    return pd.DataFrame([{"q_beta": qb, "r": r, "loglik": 0.0}
                         for qb, r in itertools.product(q_betas, rs)])


def _edges(monkeypatch, chosen: tuple, surface) -> list[list[str]]:
    monkeypatch.setattr(research, "calibrate", lambda *a, **k: (*chosen, surface))
    # a short pair keeps the file fast: the flag depends only on what calibrate returns
    pair, _ = synthetic_pair(n=400, seed=4)
    res = walk_forward(pair, WalkForwardConfig(train=200, validation=60, test=60),
                       LedgerConfig())
    assert len(res["folds"]) == 2
    return [fr["calibration_at_grid_edge"] for fr in res["folds"]]


@pytest.mark.parametrize("chosen, expected", [
    ((1e-7, 1e-8, 1e-3), ["q_beta"]),          # smallest q_beta, interior r
    ((1e-6, 1e-7, 1e-4), []),                  # both interior
    ((1e-7, 1e-8, 1e-2), ["q_beta", "r"]),     # smallest q_beta, largest r
])
def test_every_fold_names_the_parameters_chosen_on_a_grid_edge(monkeypatch, chosen, expected):
    assert _edges(monkeypatch, chosen, _surface()) == [expected] * 2


def test_a_one_value_grid_column_has_no_edge(monkeypatch):
    # with a single r on the grid the choice says nothing about a boundary
    assert _edges(monkeypatch, (1e-6, 1e-7, 1e-3), _surface(rs=(1e-3,))) == [[]] * 2


def _report(fold_flags: list) -> str:
    folds = [{"diagnostics": "d", "calibrated": {}} if flags is None else
             {"diagnostics": "d", "calibrated": {}, "calibration_at_grid_edge": flags}
             for flags in fold_flags]
    row = {"folds": len(folds), "mean_test_sharpe": 0.0, "sharpe_ci90": (None, None),
           "total_test_return": 0.0, "total_costs": 0.0, "trades": 0,
           "gated_bars": 0, "mean_z_std": 1.0}
    return format_report({"folds": folds, "aggregate": {"kalman_fixed": row}}, "SYN")


def test_the_report_warns_once_with_the_fold_count_and_the_sorted_names():
    report = _report([["r"], [], ["r", "q_beta"]])
    lines = [ln for ln in report.splitlines() if ln.startswith(WARNING)]
    assert lines == [f"{WARNING} in 2 of 3 folds (q_beta, r) — the optimum may lie "
                     "outside the predeclared grid."]
    assert "2 of 3 folds" in lines[0] and "r" in lines[0]
    # a caveat is appended above the verdict, never in place of it
    assert report.splitlines()[-1].startswith("VERDICT:")


def test_no_flagged_fold_prints_no_warning():
    assert WARNING not in _report([[], [], []])


def test_folds_without_the_key_print_no_warning_and_do_not_raise():
    assert WARNING not in _report([None, None, None])
