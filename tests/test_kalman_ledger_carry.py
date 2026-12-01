"""Pins the two-leg ledger's per-bar carry: borrow on whichever leg is short,
and financing on negative cash only.

Every other run_ledger reconciliation sets borrow_bps_pa=0 and leaves
financing off, so the carry block of kalman.ledger.run_ledger was unpinned.
Prices are flat and per-side costs are zero here, so cash moves by the carry
and by nothing else: with gross 10_000 at beta 1.0 the book is +50 / -100
shares (5_000 short notional on one leg), and 360 bps a year over 360 bars is
exactly one basis point of that notional per bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.ledger import CostConfig, LedgerConfig, run_ledger
from kalman.strategy import Decision, Position

N = 4
IDX = pd.bdate_range("2020-01-01", periods=N)
P1 = np.full(N, 100.0)          # leg 1: open == close == 100
P2 = np.full(N, 50.0)           # leg 2: open == close == 50


def _exact(expected):
    # 360 / 1e4 / 360 is 9.999999999999999e-05 in binary64, so the carry on 5_000
    # is 0.49999999999999994: pin to a billionth of a dollar, not to the bit
    return pytest.approx(expected, rel=0, abs=1e-9)


def _costs(**carry) -> CostConfig:
    return CostConfig(commission_bps=0, half_spread_bps=0, slippage_bps=0, **carry)


def _run(position: Position, cfg: LedgerConfig, beta: float = 1.0) -> pd.DataFrame:
    decisions = [Decision(t, position, "test") for t in range(N)]
    return run_ledger(IDX, P1, P2, P1, P2, decisions, np.full(N, beta), cfg)


def _book(**carry) -> LedgerConfig:
    return LedgerConfig(capital=100_000.0, gross_target=10_000.0, costs=_costs(**carry))


def test_borrow_is_charged_on_a_short_hedge_leg_from_the_fill_bar_on():
    led = _run(Position.LONG_RESIDUAL, _book(borrow_bps_pa=360, bars_per_year=360))
    assert led["s1"].tolist() == [0.0, 50.0, 50.0, 50.0]
    assert led["s2"].tolist() == [0.0, -100.0, -100.0, -100.0]      # the short is on LEG 2
    assert led["cash"].tolist() == _exact([100_000.0, 99_999.5, 99_999.0, 99_998.5])
    assert led["costs"].tolist() == _exact([0.0, 0.5, 0.5, 0.5])


def test_borrow_is_charged_the_same_when_the_short_is_on_leg_one():
    led = _run(Position.SHORT_RESIDUAL, _book(borrow_bps_pa=360, bars_per_year=360))
    assert led["s1"].tolist() == [0.0, -50.0, -50.0, -50.0]         # the short is on LEG 1
    assert led["s2"].tolist() == [0.0, 100.0, 100.0, 100.0]
    assert led["cash"].tolist() == _exact([100_000.0, 99_999.5, 99_999.0, 99_998.5])
    assert led["costs"].tolist() == _exact([0.0, 0.5, 0.5, 0.5])


def test_borrow_scales_with_bars_per_year_not_a_fixed_252():
    led = _run(Position.LONG_RESIDUAL, _book(borrow_bps_pa=360, bars_per_year=180))
    assert led["cash"].tolist() == _exact([100_000.0, 99_999.0, 99_998.0, 99_997.0])
    assert led["costs"].tolist() == _exact([0.0, 1.0, 1.0, 1.0])


def _levered(financing_bps_pa: float) -> LedgerConfig:
    # capital 1_000 buying 10_000 of leg 1 (beta 0.0 puts the whole gross there)
    return LedgerConfig(capital=1_000.0, gross_target=10_000.0, max_gross=10_000.0,
                        costs=_costs(borrow_bps_pa=0, financing_bps_pa=financing_bps_pa,
                                     bars_per_year=360))


def test_financing_is_charged_on_negative_cash_per_bar_and_compounds():
    led = _run(Position.LONG_RESIDUAL, _levered(360), beta=0.0)
    assert led["s1"].tolist() == [0.0, 100.0, 100.0, 100.0]
    assert led["costs"].iloc[0] == 0.0 and led["cash"].iloc[0] == 1_000.0
    # fill: cash 1_000 - 10_000 = -9_000, then one basis point of the 9_000 owed
    assert led["costs"].iloc[1] == _exact(0.9)
    assert led["cash"].iloc[1] == _exact(-9_000.9)
    assert led["costs"].iloc[2] == _exact(0.90009)                  # charged on -9_000.9
    assert led["cash"].iloc[2] == _exact(-9_001.80009)


def test_zero_financing_rate_charges_nothing_on_negative_cash():
    led = _run(Position.LONG_RESIDUAL, _levered(0), beta=0.0)
    assert led["costs"].tolist() == _exact([0.0, 0.0, 0.0, 0.0])
    assert led["cash"].tolist() == _exact([1_000.0, -9_000.0, -9_000.0, -9_000.0])


def test_financing_is_not_charged_on_positive_cash():
    plain = _run(Position.LONG_RESIDUAL, _book(borrow_bps_pa=360, bars_per_year=360))
    financed = _run(Position.LONG_RESIDUAL,
                    _book(borrow_bps_pa=360, financing_bps_pa=360, bars_per_year=360))
    assert (financed["cash"] > 0).all()
    assert financed["cash"].tolist() == plain["cash"].tolist()      # bit-identical
    assert financed["costs"].tolist() == plain["costs"].tolist()
