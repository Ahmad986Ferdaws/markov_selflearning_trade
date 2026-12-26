"""A REHEDGE book re-targets when beta FALLS past the threshold, not only when it rises.

kalman.ledger.run_ledger re-hedges once `abs(b_signal - beta_entry)` exceeds
rehedge_threshold. Every other REHEDGE test moves beta UP (1.0 -> 1.5,
1.0 -> 1.75), so the comparison without its abs() passed them all: a book
whose hedge ratio falls would then never be re-hedged and would carry the
stale, larger hedge for the rest of the trade.

Same six-bar fixture as tests/test_kalman_ledger_rehedge_reference.py: leg 1
rallies while the position is held and leg 2 is flat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.ledger import HedgeMode, LedgerConfig, PriceModel, run_ledger
from kalman.strategy import Decision, Position

N = 6
IDX = pd.bdate_range("2020-01-01", periods=N)
P1 = np.array([100.0, 100.0, 110.0, 120.0, 130.0, 140.0])   # leg 1: open == close
P2 = np.full(N, 50.0)                                       # leg 2: flat
FALL_PAST_THRESHOLD = [1.75, 1.75, 1.0, 1.0, 1.0, 1.0]      # a fall of 0.75 > 0.5


def _run(position: Position, betas: list[float], threshold: float) -> pd.DataFrame:
    decisions = [Decision(t, position, "test") for t in range(N)]
    cfg = LedgerConfig(price_model=PriceModel.LOG, hedge_mode=HedgeMode.REHEDGE,
                       rehedge_threshold=threshold)
    return run_ledger(IDX, P1, P2, P1, P2, decisions, np.array(betas, float), cfg)


@pytest.mark.parametrize("position", [Position.LONG_RESIDUAL, Position.SHORT_RESIDUAL])
def test_a_fall_past_the_threshold_rebalances_once_then_the_reference_moves(position):
    led = _run(position, FALL_PAST_THRESHOLD, threshold=0.5)
    turnover = led["turnover"].tolist()
    assert turnover[:3] == [0.0, 100_000.0, 0.0]      # beta 1.0 is signalled at bar 2...
    assert turnover[3] > 0.0                          # ...and filled at bar 3's open
    assert turnover[4:] == [0.0, 0.0]                 # reference is now 1.0: no drift left
    assert led["exec_ts"].isna().tolist() == [True, False, True, False, True, True]
    assert led["exec_ts"].iloc[1] == IDX[1]
    assert led["exec_ts"].iloc[3] == IDX[3]


def test_a_fall_exactly_at_the_threshold_does_not_rebalance():
    # 1.5 - 1.0 == 0.5 exactly in binary64: the comparison is strict both ways
    led = _run(Position.LONG_RESIDUAL, [1.5, 1.5, 1.0, 1.0, 1.0, 1.0], threshold=0.5)
    assert led["turnover"].tolist() == [0.0, 100_000.0, 0.0, 0.0, 0.0, 0.0]


def test_after_the_downward_rehedge_the_legs_are_in_the_new_beta_ratio():
    led = _run(Position.LONG_RESIDUAL, FALL_PAST_THRESHOLD, threshold=0.5)
    s1, s2 = led["s1"].iloc[3], led["s2"].iloc[3]
    # beta 1.0 in the LOG model: equal notionals at bar 3's fill prices
    assert abs(s2 * 50.0) == pytest.approx(abs(s1 * 120.0))
    assert abs(s1 * 120.0) > 0.0
