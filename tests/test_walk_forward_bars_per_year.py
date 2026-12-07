"""walk_forward annualizes with the ledger's bars_per_year, not a fixed 252.

The ledger charges borrow and financing per bar with
LedgerConfig.costs.bars_per_year, but walk_forward called perf_metrics and
sharpe_ci_block_bootstrap with their 252 default, so a weekly configuration
(52 bars a year) paid weekly carry and was still annualized as daily.

With borrow and financing at zero the per-bar ledger does not depend on
bars_per_year at all, so the 52 and 252 runs trade identically and differ
only by the annualization factor sqrt(52 / 252).
"""

from __future__ import annotations

import math

import pytest

from kalman.data import synthetic_pair
from kalman.ledger import CostConfig, LedgerConfig
from kalman.research import VARIANTS, WalkForwardConfig, walk_forward

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

SCALE = math.sqrt(52 / 252)


def _run(lcfg: LedgerConfig) -> dict:
    pair, _ = synthetic_pair(n=700)
    return walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120), lcfg)


@pytest.fixture(scope="module")
def weekly() -> dict:
    return _run(LedgerConfig(costs=CostConfig(bars_per_year=52, borrow_bps_pa=0.0)))


@pytest.fixture(scope="module")
def daily() -> dict:
    return _run(LedgerConfig(costs=CostConfig(bars_per_year=252, borrow_bps_pa=0.0)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_fold_vol_and_sharpe_scale_with_the_ledgers_bars_per_year(variant, weekly, daily):
    (w,), (d,) = weekly["by_variant"][variant], daily["by_variant"][variant]
    # same trades either way: only the annualization differs
    assert (w["trades"], w["total_costs"]) == (d["trades"], d["total_costs"])
    assert w["vol"] == pytest.approx(d["vol"] * SCALE)
    assert w["sharpe"] == pytest.approx(d["sharpe"] * SCALE)


def test_the_weekly_run_is_not_annualized_as_daily(weekly, daily):
    # at least one variant trades, so its vol must actually move
    assert daily["by_variant"]["kalman_fixed"][0]["vol"] > 0
    assert (weekly["by_variant"]["kalman_fixed"][0]["vol"]
            < daily["by_variant"]["kalman_fixed"][0]["vol"])


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "cash"])
def test_bootstrap_ci_scales_with_the_ledgers_bars_per_year(variant, weekly, daily):
    w, d = weekly["aggregate"][variant]["sharpe_ci90"], daily["aggregate"][variant]["sharpe_ci90"]
    assert None not in w and None not in d
    # both ends are rounded to 2 decimals before and after scaling
    assert w[0] == pytest.approx(d[0] * SCALE, abs=0.011)
    assert w[1] == pytest.approx(d[1] * SCALE, abs=0.011)
    assert w != d


def test_default_config_equals_an_explicit_default_cost_config():
    assert _run(LedgerConfig())["aggregate"] == _run(LedgerConfig(costs=CostConfig()))["aggregate"]
    assert CostConfig().bars_per_year == 252
