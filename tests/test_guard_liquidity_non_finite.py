"""A liquidity figure that is not a finite number fails closed at the floor.

`liquidity_usd < floor` is False for NaN, so enforce_decision
(app/services/guards.py) let a provider that reported liquidity_usd=nan sail
past the liquidity floor. +inf is not a measurement either. Any non-finite
figure now holds the trade with a note; None (no figure reported) and a
finite figure at or above the floor behave as before.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.schemas.trade import TradeIntent
from app.services.guards import enforce_decision

SETTINGS = Settings(liquidity_floor_usd=50_000.0)


def _enforce(action: str, liquidity: float | None):
    return enforce_decision(TradeIntent(action=action, percentage=10.0, symbol="BTC-USD"),
                            cash=1_000.0, position_qty=1.0, price=100.0,
                            liquidity_usd=liquidity, settings=SETTINGS)


@pytest.mark.parametrize("liquidity", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("action", ["BUY", "SELL"])
def test_a_non_finite_liquidity_figure_holds_the_trade_with_a_note(action, liquidity):
    out = _enforce(action, liquidity)
    assert (out.action, out.percentage) == ("HOLD", 0.0)
    assert "liquidity" in out.guard_note
    assert out.guard_note == f"liquidity {liquidity} is not a finite number"


@pytest.mark.parametrize("action", ["BUY", "SELL"])
def test_no_liquidity_figure_still_passes(action):
    out = _enforce(action, None)
    assert (out.action, out.percentage, out.guard_note) == (action, 10.0, None)


@pytest.mark.parametrize("action", ["BUY", "SELL"])
def test_a_finite_figure_exactly_at_the_floor_still_passes(action):
    out = _enforce(action, 50_000.0)
    assert (out.action, out.percentage, out.guard_note) == (action, 10.0, None)


def test_a_finite_figure_below_the_floor_keeps_its_two_decimal_note():
    out = _enforce("BUY", 49_999.0)
    assert (out.action, out.guard_note) == ("HOLD", "liquidity 49999.00 < floor 50000.00")
