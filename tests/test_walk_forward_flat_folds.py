"""The walk-forward says how many test folds each variant never traded in.

perf_metrics returns Sharpe 0.0 for a fold with no trade, and the aggregate's
mean_test_sharpe averages those zeros in with the traded folds. A variant
that sat out half its folds therefore shows a mean pulled toward 0, and
neither the result dict nor the report said so. The aggregate now carries
`flat_folds` and format_report adds one NOTE per variant that has any.
mean_test_sharpe itself is unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import VARIANTS, WalkForwardConfig, format_report, walk_forward

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")


@pytest.fixture(scope="module")
def res() -> dict:
    pair, _ = synthetic_pair(n=900, seed=4)
    return walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120),
                        LedgerConfig())


def test_flat_folds_counts_the_test_folds_with_no_trade(res):
    for v in VARIANTS:
        flat = sum(m["trades"] == 0 for m in res["by_variant"][v])
        assert res["aggregate"][v]["flat_folds"] == flat, v
    assert [m["trades"] for m in res["by_variant"]["kalman_fixed"]] == [0, 0, 0]
    assert [m["trades"] for m in res["by_variant"]["static_ols"]] == [3, 2, 1]
    assert res["aggregate"]["cash"]["flat_folds"] == 3
    assert res["aggregate"]["kalman_fixed"]["flat_folds"] == 3
    assert res["aggregate"]["static_ols"]["flat_folds"] == 0


def test_the_mean_sharpe_still_averages_every_fold(res):
    for v in VARIANTS:
        sharpes = [m["sharpe"] for m in res["by_variant"][v]]
        assert res["aggregate"][v]["mean_test_sharpe"] == float(np.mean(sharpes)), v


def test_the_real_report_notes_the_flat_variant_and_not_the_trading_one(res):
    report = format_report(res, "SYN")
    assert ("NOTE: kalman_fixed placed no trade in 3 of 3 test folds; each of those "
            "counts as Sharpe 0.00 in its mean.") in report.splitlines()
    assert "NOTE: static_ols" not in report
    assert "NOTE: cash" not in report
    assert report.splitlines()[-1].startswith("VERDICT:")


def _row(folds: int = 15, **extra) -> dict:
    return {"folds": folds, "mean_test_sharpe": -0.08, "sharpe_ci90": (-0.33, 0.35),
            "total_test_return": 0.0, "total_costs": 0.0, "trades": 0,
            "gated_bars": 0, "mean_z_std": 1.0, **extra}


def _notes(aggregate: dict) -> list[str]:
    report = format_report({"folds": [], "aggregate": aggregate}, "SYN")
    return [ln for ln in report.splitlines() if ln.startswith("NOTE:")]


def test_the_note_gives_the_flat_count_out_of_the_fold_count():
    assert _notes({"kalman_fixed": _row(flat_folds=7)}) == [
        "NOTE: kalman_fixed placed no trade in 7 of 15 test folds; each of those "
        "counts as Sharpe 0.00 in its mean."]


def test_no_flat_fold_prints_no_note():
    assert _notes({"kalman_fixed": _row(flat_folds=0)}) == []


def test_an_aggregate_without_the_key_prints_no_note():
    assert _notes({"kalman_fixed": _row()}) == []


def test_cash_never_gets_a_note():
    assert _notes({"cash": _row(flat_folds=15)}) == []
    notes = _notes({"kalman_adaptive": _row(flat_folds=5), "cash": _row(flat_folds=15)})
    assert len(notes) == 1 and notes[0].startswith("NOTE: kalman_adaptive placed no trade in 5 of 15")
