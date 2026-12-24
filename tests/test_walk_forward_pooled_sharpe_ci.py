"""The walk-forward's CI90 is bootstrapped from the pooled test returns of
every fold, each without its first bar, and rounded to 2 decimals.

Each test ledger starts with a forced 0.0 return at bar 0 (there is no
previous mark inside the slice); walk_forward drops it before pooling, as
perf_metrics does. Keeping it, or rounding to 3 decimals, survived every
existing test, and this interval is the CI90 column docs/20 publishes. The
static-OLS test ledgers are rebuilt here from each fold's own record, pooled
and bootstrapped outside walk_forward.

static_ols is used because it trades in every fold of this fixture; cash and
the Kalman variants do not, so their interval is degenerate.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import (WalkForwardConfig, _variant_signals, backtest,
                             health_from_signal, sharpe_ci_block_bootstrap, walk_forward)
from kalman.strategy import StrategyConfig

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

VARIANT = "static_ols"


@pytest.fixture(scope="module")
def case() -> dict:
    """The aggregate's interval next to each fold's rebuilt test-return array."""
    pair, _ = synthetic_pair(n=900, seed=4)
    res = walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120),
                       LedgerConfig())
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    fold_rets = []
    for fi, fold in enumerate(res["folds"]):
        tr0, tr1 = fold["train"]
        cal = fold["calibrated"]
        sigma_ref = float(np.std(np.diff(y[tr0:tr1]), ddof=1))
        z, b, _ = _variant_signals(VARIANT, y, x, tr1, cal["q_beta"], cal["q_alpha"],
                                   cal["r"], sigma_ref, train_start=tr0)
        m = res["by_variant"][VARIANT][fi]
        scfg = StrategyConfig(entry_z=m["chosen_entry_z"], exit_z=m["chosen_exit_z"])
        led = backtest(pair, z, b, scfg, LedgerConfig(), health_from_signal(z), *fold["test"])
        fold_rets.append(led["ret"].to_numpy(float))
    return {"ci": res["aggregate"][VARIANT]["sharpe_ci90"], "fold_rets": fold_rets}


def test_the_ci_is_the_bootstrap_of_the_pooled_returns_without_first_bars(case):
    assert len(case["fold_rets"]) == 3
    assert [len(r) for r in case["fold_rets"]] == [120, 120, 120]
    pooled = np.concatenate([r[1:] for r in case["fold_rets"]])
    lo, hi = sharpe_ci_block_bootstrap(pooled)
    assert case["ci"] == (round(lo, 2), round(hi, 2)) == (-2.48, -0.22)


def test_the_fixture_can_tell_whether_the_first_bars_were_dropped(case):
    # every fold's first return is the forced 0.0, and keeping the three of
    # them moves the interval
    assert [r[0] for r in case["fold_rets"]] == [0.0, 0.0, 0.0]
    lo, hi = sharpe_ci_block_bootstrap(np.concatenate(case["fold_rets"]))
    assert (round(lo, 2), round(hi, 2)) == (-2.53, -0.25)
    assert case["ci"] != (round(lo, 2), round(hi, 2))


def test_the_fixture_can_tell_two_decimals_from_three(case):
    pooled = np.concatenate([r[1:] for r in case["fold_rets"]])
    lo, hi = sharpe_ci_block_bootstrap(pooled)
    assert lo == pytest.approx(-2.4756, abs=5e-5)
    assert hi == pytest.approx(-0.2183, abs=5e-5)
    assert case["ci"] != (round(lo, 3), round(hi, 3))
    assert all(v == round(v, 2) for v in case["ci"])
