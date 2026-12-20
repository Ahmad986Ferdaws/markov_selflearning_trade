"""audit_table's filter columns must hold the StepRecord fields they are named for.

The existing tests check the row count, t_abs and that equity is non-null.
None of them looked at a value, so the prior columns could be filled from the
POSTERIOR state (the distinction the whole timing contract rests on), nis and
loglik or innovation and S could be swapped, and beta_sd could be read from
alpha's variance, all unnoticed. Three rows are compared field by field with
the record, decision and ledger row they come from. Columns are selected by
name, so extra columns do not matter.
"""

from __future__ import annotations

import math

import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import audit_table, backtest, signals_kalman
from kalman.strategy import StrategyConfig

START = 200
ROWS = (0, 57, 99)


@pytest.fixture(scope="module")
def run():
    pair, _ = synthetic_pair(n=300)
    y = pair.p1["Close"].to_numpy(float)
    x = pair.p2["Close"].to_numpy(float)
    z, b, recs = signals_kalman(y, x, 1e-5, 1e-6, 0.05, train_end=100)
    led, dec = backtest(pair, z, b, StrategyConfig(warmup=50), LedgerConfig(),
                        start=START, with_decisions=True)
    return recs, dec, led, audit_table(recs, dec, led, start=START)


@pytest.mark.parametrize("i", ROWS)
def test_filter_columns_come_from_the_record_of_the_same_absolute_bar(run, i):
    recs, _, _, at = run
    rec, row = recs[START + i], at.iloc[i]
    assert (row["t"], row["t_abs"]) == (i, rec.t) == (i, START + i)
    assert row["beta_prior"] == float(rec.x_prior[0])
    assert row["alpha_prior"] == float(rec.x_prior[1])
    assert row["innovation"] == rec.innovation
    assert row["S"] == rec.innovation_var
    assert row["z"] == rec.z
    assert row["nis"] == rec.nis
    assert row["loglik"] == rec.loglik
    assert row["beta_post"] == float(rec.x_post[0])
    assert row["alpha_post"] == float(rec.x_post[1])
    assert row["beta_sd"] == math.sqrt(rec.P_post[0, 0])


@pytest.mark.parametrize("i", ROWS)
def test_the_fields_that_could_be_mixed_up_are_distinct_on_the_pinned_rows(run, i):
    # a swap is only visible where the two values differ
    recs, _, _, _ = run
    rec = recs[START + i]
    assert float(rec.x_prior[0]) != float(rec.x_post[0])
    assert float(rec.x_prior[1]) != float(rec.x_post[1])
    assert rec.innovation != rec.innovation_var
    assert rec.nis != rec.loglik
    assert rec.P_post[0, 0] != rec.P_post[1, 1]


@pytest.mark.parametrize("i", ROWS)
def test_decision_and_ledger_columns_come_from_the_same_slice_local_row(run, i):
    _, dec, led, at = run
    row, led_row = at.iloc[i], led.iloc[i]
    assert dec[i].t == i
    assert row["decision"] == dec[i].reason
    assert row["target"] == dec[i].target.name
    for col in ("s1", "s2", "cash", "equity", "turnover", "costs", "fill_reason"):
        assert row[col] == led_row[col], col


def test_the_table_has_one_row_per_ledger_bar(run):
    _, dec, led, at = run
    assert len(at) == len(led) == len(dec) == 100
