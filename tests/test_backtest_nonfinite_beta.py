"""backtest must gate a non-finite hedge ratio, not trade it as beta 0.

kalman.research.backtest used to map a NaN or infinite beta to 0.0 before
handing it to the state machine, so the extreme-beta gate (beta_min <= beta
<= beta_max) passed and the bar entered a position. The ledger, sizing from
np.nan_to_num(beta), then put the whole gross in one leg: an unhedged trade.
StateMachine.decide already gates NaN and +-inf on its own; backtest must
let it.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import backtest
from kalman.strategy import Position, StrategyConfig


def _run(beta_at_5: float):
    pair, _ = synthetic_pair(n=40)
    z = np.zeros(40)
    z[5] = -3.0
    beta = np.ones(40)
    beta[5] = beta_at_5
    return backtest(pair, z, beta, StrategyConfig(warmup=0), LedgerConfig(),
                    with_decisions=True)


@pytest.mark.parametrize("bad_beta", [np.nan, np.inf, -np.inf])
def test_non_finite_beta_is_gated_flat_and_never_trades(bad_beta):
    led, dec = _run(bad_beta)
    assert dec[5].reason == "gate:extreme-beta"
    assert dec[5].target is Position.FLAT
    assert led.iloc[6]["gross"] == 0.0
    assert led.iloc[6]["turnover"] == 0.0


def test_finite_beta_control_enters_a_hedged_position():
    led, dec = _run(1.0)
    assert dec[5].reason == "enter-long-residual"
    assert led.iloc[6]["s1"] != 0.0
    assert led.iloc[6]["s2"] != 0.0
