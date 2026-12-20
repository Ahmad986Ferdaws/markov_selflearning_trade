"""Pins for the walk-forward's per-fold z diagnostics and its aggregate totals.

docs/20's table publishes trades, gated bars, costs and z-std straight from
these fields, yet each of these went unnoticed by the suite: z_std_test or the
innovation diagnostics taken from the VALIDATION window instead of the test
window, a median where mean_z_std is a mean, a mean (or a max) where the
totals are sums, and the fold's qualification text computed in log space on a
LEVEL run. Every value is recomputed here outside walk_forward.
"""

from __future__ import annotations

import numpy as np
import pytest

import kalman.research as research
from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig, PriceModel
from kalman.pairs import qualify_pair
from kalman.research import (VARIANTS, WalkForwardConfig, _variant_signals,
                             innovation_diagnostics, walk_forward)

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

SIZES = dict(train=400, validation=120, test=120)
KALMAN = ("kalman_fixed", "kalman_adaptive")
OLS = ("static_ols", "rolling_ols", "ew_ols")


@pytest.fixture(scope="module")
def run():
    """walk_forward's result plus, per (fold, non-cash variant), the signal
    stream and filter records rebuilt from that fold's own calibration."""
    pair, _ = synthetic_pair(n=900, seed=4)
    res = walk_forward(pair, WalkForwardConfig(**SIZES), LedgerConfig())
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    rebuilt = {}
    for fi, fold in enumerate(res["folds"]):
        tr0, tr1 = fold["train"]
        cal = fold["calibrated"]
        sigma_ref = float(np.std(np.diff(y[tr0:tr1]), ddof=1))
        for v in KALMAN + OLS:
            if fi > 0 and v in ("rolling_ols", "ew_ols"):
                rebuilt[fi, v] = rebuilt[0, v]      # no training window: same stream
                continue
            z, _, recs = _variant_signals(v, y, x, tr1, cal["q_beta"], cal["q_alpha"],
                                          cal["r"], sigma_ref, train_start=tr0)
            rebuilt[fi, v] = (z, recs)
    return res, rebuilt


def test_z_std_test_is_the_sample_std_of_the_finite_test_window_z(run):
    res, rebuilt = run
    for (fi, v), (z, _) in rebuilt.items():
        va1, te1 = res["folds"][fi]["test"]
        ztest = z[va1:te1]
        expected = float(np.std(ztest[np.isfinite(ztest)], ddof=1))
        assert res["by_variant"][v][fi]["z_std_test"] == pytest.approx(expected, rel=1e-12), \
            (fi, v)


def test_innovation_diagnostics_cover_the_test_window_for_kalman_variants_only(run):
    res, rebuilt = run
    for (fi, v), (_, recs) in rebuilt.items():
        m = res["by_variant"][v][fi]
        if v in KALMAN:
            va1, te1 = res["folds"][fi]["test"]
            assert m["innovations"] == innovation_diagnostics(recs[va1:te1]), (fi, v)
            assert m["innovations"]["n"] == te1 - va1
        else:
            assert recs is None
            assert "innovations" not in m
    for m in res["by_variant"]["cash"]:
        assert "innovations" not in m


def test_aggregate_totals_are_sums_over_folds_and_the_rest_are_means(run):
    res, _ = run
    for v in VARIANTS:
        ms, agg = res["by_variant"][v], res["aggregate"][v]
        assert len(ms) == 3
        assert agg["total_costs"] == pytest.approx(sum(m["total_costs"] for m in ms))
        assert agg["trades"] == sum(m["trades"] for m in ms)
        assert agg["gated_bars"] == sum(m["gated_bars"] for m in ms)
        assert agg["mean_test_sharpe"] == pytest.approx(
            sum(m["sharpe"] for m in ms) / 3)
        if v == "cash":
            assert agg["mean_z_std"] is None
            assert [m["z_std_test"] for m in ms] == [None, None, None]
        else:
            assert agg["mean_z_std"] == pytest.approx(
                sum(m["z_std_test"] for m in ms) / 3, rel=1e-12)
    assert res["aggregate"]["static_ols"]["gated_bars"] == 109


def test_the_fixture_can_tell_a_sum_from_a_mean_or_a_max_and_a_mean_from_a_median(run):
    res, _ = run
    ms = res["by_variant"]["static_ols"]
    agg = res["aggregate"]["static_ols"]
    costs = [m["total_costs"] for m in ms]
    trades = [m["trades"] for m in ms]
    assert min(costs) > 0 and agg["total_costs"] > max(costs)
    assert min(trades) > 0 and agg["trades"] > max(trades)
    assert agg["gated_bars"] > max(m["gated_bars"] for m in ms)
    for v in KALMAN + OLS:
        zs = [m["z_std_test"] for m in res["by_variant"][v]]
        assert res["aggregate"][v]["mean_z_std"] != pytest.approx(float(np.median(zs)))


def test_a_level_run_reports_level_space_qualification_diagnostics(monkeypatch):
    # the qualification text does not depend on the calibrated Q/R; a fixed
    # cell skips the likelihood grid and keeps this file fast
    monkeypatch.setattr(research, "calibrate", lambda *a, **k: (1e-5, 1e-6, 1e-3, None))
    pair, _ = synthetic_pair(n=700, seed=4)
    res = walk_forward(pair, WalkForwardConfig(**SIZES),
                       LedgerConfig(price_model=PriceModel.LEVEL), use_log=False)
    assert [fold["train"] for fold in res["folds"]] == [(0, 400)]
    level_text = qualify_pair(pair, 400, use_log=False).summary()
    assert res["folds"][0]["diagnostics"] == level_text
    assert level_text != qualify_pair(pair, 400, use_log=True).summary()
