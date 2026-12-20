"""When run_phase0_report (app/services/regime.py) prints its cost NOTE.

The existing "note only when earned" test uses a frame with no scored bull
day, so both Sharpes are 0.0 and only the never-held branch runs: replacing
the NOTE's condition with `elif True:` left the suite green. This frame holds
a position (31 scored bull days), so the condition itself is exercised.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is
downloaded. Only the NOTE lines are asserted.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache, regime
from app.services.regime import run_phase0_report, walk_forward_backtest

COST_NOTE = "NOTE: Costs should typically lower Sharpe vs no-cost run."
NEVER_HELD = "never held a position"


def _frame() -> pd.DataFrame:
    closes = 100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.001, 0.02, 300)))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=300, freq="D"))


@pytest.fixture
def frame(monkeypatch) -> pd.DataFrame:
    served = _frame()
    assert int((walk_forward_backtest(served).states == "bull").sum()) == 31   # the premise
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (served, "synthetic"))
    return served


def test_costs_that_lower_the_sharpe_print_no_note(frame):
    free = walk_forward_backtest(frame, fee_pct=0, slippage_pct=0)
    costed = walk_forward_backtest(frame, fee_pct=0.3, slippage_pct=0.5)
    assert costed.annual_sharpe < free.annual_sharpe                # the premise

    out = run_phase0_report(symbol="X")

    assert COST_NOTE not in out
    assert NEVER_HELD not in out


def test_zero_costs_print_no_note_although_both_sharpes_are_equal(frame):
    free = walk_forward_backtest(frame, fee_pct=0, slippage_pct=0)
    assert free.annual_sharpe != 0                                  # a position was held

    out = run_phase0_report(symbol="X", fee_pct=0, slippage_pct=0)

    assert COST_NOTE not in out
    assert NEVER_HELD not in out


@pytest.mark.parametrize("costed_sharpe", [1.0, 1.5])
def test_a_costed_sharpe_that_is_not_lower_ends_the_report_with_the_note(
        monkeypatch, frame, costed_sharpe):
    real = regime.walk_forward_backtest

    def fake(history, **kwargs):
        free = kwargs.get("fee_pct", 0) == 0 and kwargs.get("slippage_pct", 0) == 0
        return replace(real(history, **kwargs), annual_sharpe=1.0 if free else costed_sharpe)

    monkeypatch.setattr(regime, "walk_forward_backtest", fake)

    out = run_phase0_report(symbol="X")

    assert out.splitlines()[-1] == COST_NOTE
    assert NEVER_HELD not in out


def test_a_costed_sharpe_just_below_the_free_one_prints_no_note(monkeypatch, frame):
    real = regime.walk_forward_backtest

    def fake(history, **kwargs):
        free = kwargs.get("fee_pct", 0) == 0 and kwargs.get("slippage_pct", 0) == 0
        return replace(real(history, **kwargs), annual_sharpe=1.0 if free else 0.999)

    monkeypatch.setattr(regime, "walk_forward_backtest", fake)

    assert COST_NOTE not in run_phase0_report(symbol="X")
