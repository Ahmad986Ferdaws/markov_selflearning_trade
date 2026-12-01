"""Pins the guard notes of app/services/guards.py::enforce_decision verbatim.

The note is stored in Trade.guard_note and returned by GET /runs/{id}/trades,
so it is the only record of WHY an intent was clamped or rejected.
tests/test_guard_boundaries.py and tests/test_guards.py check each guard's
threshold and that a note mentions the right word; this file pins the text,
because a note that rounds 9999.6 up to the floor it failed contradicts
itself, and a clamp note with its arrow reversed reads as the opposite event.
"""

from __future__ import annotations

from app.config import Settings
from app.schemas.trade import TradeIntent
from app.services.guards import enforce_decision


def _enforce(action: str, pct: float, settings: Settings, *, cash=1_000.0, qty=0.0,
             liquidity=None):
    intent = TradeIntent(action=action, percentage=pct, symbol="BTC-USD")
    return enforce_decision(intent, cash=cash, position_qty=qty, price=100.0,
                            liquidity_usd=liquidity, settings=settings)


def test_liquidity_note_does_not_round_the_shortfall_up_to_the_floor():
    out = _enforce("BUY", 10.0, Settings(liquidity_floor_usd=10_000.0), liquidity=9_999.6)
    assert out.action == "HOLD"
    assert out.guard_note == "liquidity 9999.60 < floor 10000.00"


def test_allocation_clamp_note_reads_requested_then_enforced():
    out = _enforce("BUY", 40.0, Settings(max_allocation_pct=15.0))
    assert (out.action, out.percentage) == ("BUY", 15.0)
    assert out.guard_note == "allocation clamped 40.0% -> 15.0%"


def test_a_sell_whose_size_underflows_to_zero_is_rejected_as_zero_size():
    # 5e-324 is the smallest positive float: 1% of it underflows to 0.0, so the
    # position is not empty but the order is
    assert 5e-324 > 0 and 5e-324 * (1 / 100.0) == 0.0
    out = _enforce("SELL", 1.0, Settings(), qty=5e-324)
    assert (out.action, out.percentage) == ("HOLD", 0.0)
    assert out.guard_note == "reject SELL: zero size"
