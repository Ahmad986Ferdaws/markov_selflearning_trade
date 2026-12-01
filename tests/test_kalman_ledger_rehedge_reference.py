"""Pins the REHEDGE hedge reference in kalman.ledger.run_ledger.

A REHEDGE book re-targets only when the signalled beta has drifted more than
rehedge_threshold away from the beta of the LAST FILL (`beta_entry`). The
existing REHEDGE tests assert only that turnover after a beta jump is
positive, which also holds for a ledger that never commits the reference and
rebalances on every bar. Here leg 1 rallies while the position is held, so a
book that rebalanced without cause would show turnover on every bar.

tests/test_kalman_ledger.py::test_missed_rehedge_fill_retries_next_bar covers
the missed-fill half of the same bookkeeping.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from kalman.ledger import HedgeMode, LedgerConfig, PriceModel, run_ledger
from kalman.strategy import Decision, Position

N = 6
IDX = pd.bdate_range("2020-01-01", periods=N)
P1 = np.array([100.0, 100.0, 110.0, 120.0, 130.0, 140.0])   # leg 1: open == close
P2 = np.full(N, 50.0)                                       # leg 2: flat


def _run(position: Position, betas: list[float], threshold: float) -> pd.DataFrame:
    decisions = [Decision(t, position, "test") for t in range(N)]
    cfg = LedgerConfig(price_model=PriceModel.LOG, hedge_mode=HedgeMode.REHEDGE,
                       rehedge_threshold=threshold)
    return run_ledger(IDX, P1, P2, P1, P2, decisions, np.array(betas, float), cfg)


def test_constant_beta_never_rebalances_even_though_prices_move():
    led = _run(Position.LONG_RESIDUAL, [1.0] * N, threshold=0.1)
    assert led["turnover"].tolist() == [0.0, 100_000.0, 0.0, 0.0, 0.0, 0.0]
    assert led["exec_ts"].isna().tolist() == [True, False, True, True, True, True]
    assert led["exec_ts"].iloc[1] == IDX[1]


def test_drift_exactly_at_the_threshold_does_not_rebalance():
    # 1.5 - 1.0 == 0.5 exactly in binary64: the comparison is strict
    led = _run(Position.LONG_RESIDUAL, [1.0, 1.0, 1.5, 1.5, 1.5, 1.5], threshold=0.5)
    assert led["turnover"].tolist() == [0.0, 100_000.0, 0.0, 0.0, 0.0, 0.0]
    assert led["exec_ts"].isna().tolist() == [True, False, True, True, True, True]


def test_drift_past_the_threshold_rebalances_once_then_the_reference_moves():
    led = _run(Position.LONG_RESIDUAL, [1.0, 1.0, 1.75, 1.75, 1.75, 1.75], threshold=0.5)
    turnover = led["turnover"].tolist()
    assert turnover[:3] == [0.0, 100_000.0, 0.0]      # beta 1.75 is signalled at bar 2...
    assert turnover[3] > 0.0                          # ...and filled at bar 3's open
    assert turnover[4:] == [0.0, 0.0]                 # reference is now 1.75: no drift left
    assert led["exec_ts"].isna().tolist() == [True, False, True, False, True, True]
    assert led["exec_ts"].iloc[3] == IDX[3]


def test_a_flat_book_records_no_fill_however_far_beta_drifts():
    led = _run(Position.FLAT, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], threshold=0.1)
    assert led["exec_ts"].isna().all()
    assert led["fill_reason"].tolist() == [""] * N
    assert led["turnover"].tolist() == [0.0] * N
