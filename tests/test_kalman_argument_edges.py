"""Inclusive edges of the kalman window, block and slice argument checks.

Each check below has a boundary value that is VALID and one just outside it,
and until now only values far from the boundary were tested: a rolling window
of exactly 3, a float window that is inside the range (the tested float, 2.5,
fails the range check anyway), a bootstrap block of exactly 1, and a backtest
start of -1 (which would wrap to the last bar). The messages are pinned too,
so a shared integer-check helper has to keep them.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import (backtest, sharpe_ci_block_bootstrap, signals_ew_ols,
                             signals_rolling_ols)
from kalman.strategy import StrategyConfig

N = 60


@pytest.fixture(scope="module")
def arrays() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 0.01, N)) + 4.0
    y = 1.5 * x + 0.3 + rng.normal(0, 0.01, N)
    return y, x


def test_rolling_ols_accepts_the_smallest_window_of_three(arrays):
    y, x = arrays
    z, beta = signals_rolling_ols(y, x, window=3, z_window=5)
    assert len(z) == len(beta) == N
    # the fit on bar t uses bars [t-3, t): nothing before bar 3, everything after
    assert np.isnan(beta[:3]).all()
    assert np.isfinite(beta[3:]).all()


def test_rolling_ols_refuses_a_float_window_inside_the_range(arrays):
    y, x = arrays
    with pytest.raises(ValueError, match=r"signals_rolling_ols: window must be an int "
                                         r"in \[3, 60\)"):
        signals_rolling_ols(y, x, window=10.0, z_window=5)


@pytest.mark.parametrize("lam", ["0.9", 1 + 0j, None])
def test_ew_ols_refuses_a_forgetting_factor_that_is_not_a_real_number(arrays, lam):
    y, x = arrays
    with pytest.raises(ValueError, match="lam must be a forgetting factor"):
        signals_ew_ols(y, x, lam=lam)


def test_block_bootstrap_accepts_a_block_of_one_and_a_single_resample():
    rets = np.random.default_rng(1).normal(0.0005, 0.01, 50)
    lo, hi = sharpe_ci_block_bootstrap(rets, block=1, n_boot=1)
    # one resample: both percentiles are that resample's Sharpe
    assert np.isfinite(lo)
    assert lo == hi


def test_backtest_refuses_a_start_of_minus_one():
    pair, _ = synthetic_pair(n=100)
    with pytest.raises(ValueError, match="start must be >= 0, got -1"):
        backtest(pair, np.zeros(100), np.ones(100), StrategyConfig(), LedgerConfig(),
                 start=-1)
