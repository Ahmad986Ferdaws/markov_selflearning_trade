"""run_ledger re-validates a config that was mutated after construction.

LedgerConfig and CostConfig are mutable dataclasses, so their __post_init__
checks say nothing about the values a caller sets afterwards. run_ledger calls
cfg.__post_init__(), which calls cfg.costs.__post_init__(); without those two
calls a negative borrow rate would PAY the short seller and a negative capital
would be accounted. Neither call was pinned by a test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.ledger import LedgerConfig, run_ledger
from kalman.strategy import Decision, Position

N = 3


def _run(cfg: LedgerConfig) -> pd.DataFrame:
    index = pd.bdate_range("2024-01-01", periods=N)
    flat = np.full(N, 100.0)
    decisions = [Decision(t, Position.FLAT, "no-signal") for t in range(N)]
    return run_ledger(index, flat, flat, flat, flat, decisions, np.ones(N), cfg)


def test_a_default_config_runs_three_flat_bars():
    ledger = _run(LedgerConfig())
    assert len(ledger) == N
    assert ledger["equity"].tolist() == [100_000.0] * N
    assert ledger["costs"].tolist() == [0.0] * N


def test_a_borrow_rate_made_negative_after_construction_is_refused():
    cfg = LedgerConfig()
    _run(cfg)                                  # valid as constructed
    cfg.costs.borrow_bps_pa = -25.0
    with pytest.raises(ValueError, match=r"^borrow_bps_pa must be finite and nonnegative$"):
        _run(cfg)


def test_a_capital_made_negative_after_construction_is_refused():
    cfg = LedgerConfig()
    cfg.capital = -1.0
    with pytest.raises(ValueError, match=r"^capital must be finite and positive$"):
        _run(cfg)
