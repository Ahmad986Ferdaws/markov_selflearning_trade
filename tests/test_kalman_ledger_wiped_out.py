"""A pairs ledger whose equity reaches zero must stop, not keep accounting.

run_ledger marks equity with no floor and takes pct_change of it. Once the
base is negative a further LOSS is a POSITIVE return, so a book levered 10x
that loses everything went on to report a positive Sharpe. LedgerConfig
accepts that leverage (max_gross is an absolute cap, not a multiple of
capital), so the ledger itself has to refuse a non-positive equity base.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.ledger import LedgerConfig, run_ledger
from kalman.strategy import Decision, Position

N = 12
IDX = pd.bdate_range("2020-01-01", periods=N)
P1 = np.array([100.0, 100.0, 100.0, 100.0, 88.0, 85.0, 82.0, 79.0, 76.0, 73.0, 70.0, 67.0])
P2 = np.full(N, 100.0)                       # leg 2: flat; open == close on both legs
BETAS = np.full(N, 0.01)


def _run(capital: float) -> pd.DataFrame:
    decisions = [Decision(t, Position.LONG_RESIDUAL, "test") for t in range(N)]
    cfg = LedgerConfig(capital=capital, gross_target=200_000)
    return run_ledger(IDX, P1, P2, P1, P2, decisions, BETAS, cfg)


def test_a_ten_times_levered_book_that_loses_everything_raises_at_the_wipe_out_bar():
    with pytest.raises(ValueError, match=r"run_ledger: equity is -\d+\.\d\d at bar 4: "
                                         r"the account is wiped out"):
        _run(capital=20_000)


def test_the_error_says_why_the_run_cannot_continue():
    with pytest.raises(ValueError, match="returns on a non-positive base are undefined"):
        _run(capital=20_000)


def test_the_same_path_with_enough_capital_is_accounted_to_the_last_bar():
    led = _run(capital=100_000)
    assert len(led) == N
    assert (led["equity"] > 0).all()
    assert led["equity"].iloc[-1] < 100_000      # it still lost money; it just survived
    assert np.isfinite(led["ret"]).all()
