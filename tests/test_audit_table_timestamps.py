"""audit_table must carry the ledger's bar and execution timestamps.

strategy.py's timing contract names observation, signal, order and execution
timestamps and LedgerRow records obs_ts and exec_ts, but audit_table kept only
the slice-local bar number: a RangeIndex and no date, so no row could be
matched to a calendar day or to the time of its fill.
"""

from __future__ import annotations

import pandas as pd
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import audit_table, backtest, signals_kalman
from kalman.strategy import StrategyConfig

N, START = 300, 200


@pytest.fixture(scope="module")
def run():
    pair, _ = synthetic_pair(n=N)
    c1 = pair.p1["Close"].to_numpy(float)
    c2 = pair.p2["Close"].to_numpy(float)
    z, b, recs = signals_kalman(c1, c2, 1e-5, 1e-6, 0.05, train_end=100)
    # a low entry threshold so this short slice is sure to trade
    scfg = StrategyConfig(entry_z=0.5, exit_z=0.1, warmup=10)
    led, dec = backtest(pair, z, b, scfg, LedgerConfig(), start=START, with_decisions=True)
    return pair, led, audit_table(recs, dec, led, start=START)


def test_obs_ts_is_the_calendar_bar_of_every_row(run):
    pair, _, at = run
    assert len(at) == N - START
    assert pd.DatetimeIndex(at["obs_ts"]).equals(pair.index[START:N])
    assert at["t_abs"].tolist() == list(range(START, N))


def test_exec_ts_is_the_fill_bar_on_rows_that_filled_and_null_elsewhere(run):
    _, _, at = run
    filled = at["fill_reason"] != ""
    assert filled.sum() >= 2                       # the slice really traded
    assert not filled.all()
    assert (at.loc[filled, "exec_ts"] == at.loc[filled, "obs_ts"]).all()
    assert at.loc[~filled, "exec_ts"].isna().all()
    assert at.loc[filled, "turnover"].gt(0).all()


def test_the_timestamps_lead_the_ledger_columns_and_match_the_ledger(run):
    _, led, at = run
    assert list(at.columns[-9:]) == ["obs_ts", "exec_ts", "s1", "s2", "cash", "equity",
                                     "turnover", "costs", "fill_reason"]
    assert at["obs_ts"].tolist() == led.index.tolist()
    assert at["exec_ts"].isna().tolist() == led["exec_ts"].isna().tolist()
