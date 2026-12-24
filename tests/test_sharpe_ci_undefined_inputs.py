"""sharpe_ci_block_bootstrap on inputs whose Sharpe is undefined or unusable.

A series with no variation has no Sharpe: the function used to report it as
an interval known exactly, [0.0, 0.0] for all zeros and [9.1e16, 9.1e16] for
a constant 1% (np.std of 100 equal values is a 1.7e-18 residue, not 0). A
NaN series also came back as (0.0, 0.0) and one inf produced a finite
interval plus RuntimeWarnings. A constant series now returns (nan, nan),
which the walk-forward stores as (None, None) and the report prints as
'n/a'; a non-finite or non-1-D input is refused by name.

perf_metrics' own convention (Sharpe 0.0 on zero std) is pinned by
tests/test_perf_metrics_degenerate.py and is not changed here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import (WalkForwardConfig, format_report, sharpe_ci_block_bootstrap,
                             walk_forward)

REFUSED = "sharpe_ci_block_bootstrap: rets must be a one-dimensional array of finite returns"


@pytest.mark.parametrize("rets", [np.zeros(100), np.full(100, 0.01), np.full(100, -0.002)])
def test_a_constant_series_has_an_undefined_interval(rets):
    lo, hi = sharpe_ci_block_bootstrap(rets)
    assert math.isnan(lo) and math.isnan(hi)       # was (0.0, 0.0) or (9.1e16, 9.1e16)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_return_is_refused_by_name(bad):
    rets = np.random.default_rng(0).normal(0.0, 0.01, 100)
    rets[37] = bad
    with pytest.raises(ValueError, match=REFUSED):
        sharpe_ci_block_bootstrap(rets)


def test_a_two_dimensional_array_is_refused_by_name():
    rets = np.random.default_rng(0).normal(0.0, 0.01, (50, 2))
    with pytest.raises(ValueError, match=REFUSED):
        sharpe_ci_block_bootstrap(rets)


def test_a_varying_series_still_gets_a_finite_ordered_interval():
    rets = np.random.default_rng(0).normal(0.0, 0.01, 200)
    lo, hi = sharpe_ci_block_bootstrap(rets)
    assert math.isfinite(lo) and math.isfinite(hi)
    assert lo < hi
    # a plain list is converted, not rejected
    assert sharpe_ci_block_bootstrap(rets.tolist()) == (lo, hi)


def test_a_series_too_short_for_two_blocks_is_still_undefined_not_an_error():
    lo, hi = sharpe_ci_block_bootstrap(np.random.default_rng(0).normal(0.0, 0.01, 39))
    assert math.isnan(lo) and math.isnan(hi)
    lo, hi = sharpe_ci_block_bootstrap(np.array([]))
    assert math.isnan(lo) and math.isnan(hi)


# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this test is about.
@pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")
def test_the_walk_forward_reports_no_interval_for_cash():
    pair, _ = synthetic_pair(n=900, seed=4)
    res = walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120),
                       LedgerConfig())
    assert res["aggregate"]["cash"]["sharpe_ci90"] == (None, None)
    # kalman_fixed never trades on this fixture, so its returns are constant too
    assert res["aggregate"]["kalman_fixed"]["trades"] == 0
    assert res["aggregate"]["kalman_fixed"]["sharpe_ci90"] == (None, None)
    # a variant that trades keeps a real interval
    lo, hi = res["aggregate"]["static_ols"]["sharpe_ci90"]
    assert lo < hi

    cash_row = next(ln for ln in format_report(res, "SYN").splitlines()
                    if ln.startswith("cash"))
    assert "n/a" in cash_row
    assert "[0.0,0.0]" not in cash_row
