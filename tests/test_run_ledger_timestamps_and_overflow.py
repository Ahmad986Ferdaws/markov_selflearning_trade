"""run_ledger refuses timestamps that are not unique, and an account that overflows.

Only a reversed index was pinned (tests/test_pairs_accounting_boundaries.py).
A duplicated stamp is still monotonic increasing, so the `is_unique` term is
the only thing that refuses it; removing that term, or the non-finite
accounting check, survived every test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.ledger import LedgerConfig, run_ledger
from kalman.strategy import Decision, Position

TIMESTAMPS = "run_ledger: timestamps must be unique and chronological"


def _run(index, close1=None, target: Position = Position.FLAT,
         cfg: LedgerConfig | None = None) -> pd.DataFrame:
    n = len(index)
    flat = np.full(n, 100.0)
    close1 = flat if close1 is None else np.asarray(close1, float)
    decisions = [Decision(t, target, "test") for t in range(n)]
    return run_ledger(index, flat, flat, close1, flat, decisions, np.ones(n),
                      LedgerConfig() if cfg is None else cfg)


def test_a_duplicated_timestamp_is_refused_although_it_is_monotonic():
    index = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-02", "2024-01-03"])
    assert index.is_monotonic_increasing and not index.is_unique
    with pytest.raises(ValueError, match=f"^{TIMESTAMPS}$"):
        _run(index)


def test_a_missing_timestamp_is_refused():
    index = pd.DatetimeIndex(["2024-01-01", pd.NaT, "2024-01-03"])
    with pytest.raises(ValueError, match=f"^{TIMESTAMPS}$"):
        _run(index)


@pytest.mark.parametrize("index", [
    pd.RangeIndex(3),
    ["2024-01-01", "2024-01-02", "2024-01-03"],
], ids=["RangeIndex", "list"])
def test_an_index_that_is_not_a_datetime_index_is_refused(index):
    with pytest.raises(ValueError, match=f"^{TIMESTAMPS}$"):
        _run(index)


def test_the_same_bars_with_unique_timestamps_are_accounted():
    ledger = _run(pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]))
    assert ledger["equity"].tolist() == [100_000.0] * 4


def test_an_account_that_overflows_is_refused_at_the_bar_where_it_happens():
    index = pd.bdate_range("2024-01-01", periods=4)
    cfg = LedgerConfig(capital=1e308, gross_target=1e308, max_gross=1e308)
    with pytest.raises(ValueError, match=r"^non-finite ledger accounting at bar 2$"):
        _run(index, close1=[100.0, 100.0, 200.0, 200.0], target=Position.LONG_RESIDUAL, cfg=cfg)
