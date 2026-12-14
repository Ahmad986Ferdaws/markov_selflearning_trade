"""audit_table must refuse records or decisions that do not cover the ledger.

It sliced recs[start:start+len(led)] and left-merged the ledger onto that
slice, so a start too close to the end silently dropped ledger rows (start=395
gave 5 audit rows for a 100-row ledger), a negative start surfaced as a
KeyError 't' from the merge, and a short decisions list was padded with None.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import audit_table, backtest, signals_kalman
from kalman.strategy import StrategyConfig

N = 400


@pytest.fixture(scope="module")
def run():
    pair, _ = synthetic_pair(n=N)
    c1 = pair.p1["Close"].to_numpy(float)
    c2 = pair.p2["Close"].to_numpy(float)
    z, b, recs = signals_kalman(c1, c2, 1e-5, 1e-6, 0.05, train_end=100)
    led, dec = backtest(pair, z, b, StrategyConfig(warmup=50), LedgerConfig(),
                        start=300, with_decisions=True)
    return recs, dec, led


def test_records_that_end_before_the_ledger_are_refused(run):
    recs, dec, led = run
    with pytest.raises(ValueError, match=r"records cover bars \[0, 400\) but the ledger "
                                         r"needs \[395, 495\)"):
        audit_table(recs, dec, led, start=395)


def test_negative_start_is_refused_not_a_key_error(run):
    recs, dec, led = run
    with pytest.raises(ValueError, match=r"ledger needs \[-100, 0\)"):
        audit_table(recs, dec, led, start=-100)


def test_short_decision_list_is_refused(run):
    recs, dec, led = run
    with pytest.raises(ValueError, match="99 decisions for a 100-row ledger"):
        audit_table(recs, dec[:-1], led, start=300)


@pytest.mark.parametrize("start", [300.0, True])
def test_non_int_start_is_refused(run, start):
    recs, dec, led = run
    with pytest.raises(ValueError, match="start must be an int"):
        audit_table(recs, dec, led, start=start)


def test_covering_records_still_build_one_row_per_ledger_bar(run):
    recs, dec, led = run
    for start in (300, np.int64(300)):
        at = audit_table(recs, dec, led, start=start)
        assert len(at) == len(led) == 100
        assert int(at["t_abs"].iloc[0]) == 300
        assert at["equity"].notna().all()
