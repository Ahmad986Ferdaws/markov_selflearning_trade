"""enforce_decision holds instead of trading when cash or position is not finite.

The BUY check `notional <= 0 or cash <= 0` and the SELL check
`position_qty <= 0` in app/services/guards.py are both False for NaN, so a
corrupt run row (cash or position_qty NaN or inf) passed the guard as a fill
and poisoned the ledger. Any non-HOLD intent on such an account is now reduced
to HOLD with a guard note; a HOLD intent and finite accounts are unchanged.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.schemas.trade import TradeIntent
from app.services.guards import EnforcedDecision, enforce_decision

NAN = float("nan")
INF = float("inf")


def _enforce(action: str, pct: float, *, cash: float, qty: float):
    return enforce_decision(TradeIntent(action=action, percentage=pct, symbol="BTC-USD"),
                            cash=cash, position_qty=qty, price=100.0,
                            liquidity_usd=None, settings=Settings(_env_file=None))


@pytest.mark.parametrize(("cash", "shown"), [(NAN, "nan"), (INF, "inf"), (-INF, "-inf")])
def test_a_buy_with_non_finite_cash_is_held_with_a_note(cash, shown):
    out = _enforce("BUY", 10.0, cash=cash, qty=0.0)
    assert out == EnforcedDecision(
        action="HOLD", percentage=0.0,
        guard_note=f"reject BUY: invalid account state cash={shown} position=0.0",
    )


@pytest.mark.parametrize(("qty", "shown"), [(NAN, "nan"), (INF, "inf")])
def test_a_sell_with_a_non_finite_position_is_held_with_a_note(qty, shown):
    out = _enforce("SELL", 50.0, cash=1_000.0, qty=qty)
    assert out == EnforcedDecision(
        action="HOLD", percentage=0.0,
        guard_note=f"reject SELL: invalid account state cash=1000.0 position={shown}",
    )


def test_a_buy_is_held_when_only_the_position_is_non_finite():
    out = _enforce("BUY", 10.0, cash=1_000.0, qty=NAN)
    assert (out.action, out.percentage) == ("HOLD", 0.0)
    assert out.guard_note == "reject BUY: invalid account state cash=1000.0 position=nan"


def test_a_hold_intent_stays_a_plain_hold_without_a_note():
    out = _enforce("HOLD", 0.0, cash=NAN, qty=NAN)
    assert out == EnforcedDecision(action="HOLD", percentage=0.0, guard_note=None)


def test_finite_accounts_are_unchanged():
    assert _enforce("BUY", 10.0, cash=1_000.0, qty=0.0) == EnforcedDecision("BUY", 10.0, None)
    assert _enforce("SELL", 50.0, cash=1_000.0, qty=2.0) == EnforcedDecision("SELL", 50.0, None)
    assert _enforce("BUY", 10.0, cash=0.0, qty=0.0) == EnforcedDecision(
        "HOLD", 0.0, "reject BUY: insufficient cash")
    assert _enforce("SELL", 50.0, cash=1_000.0, qty=0.0) == EnforcedDecision(
        "HOLD", 0.0, "reject SELL: no position (no shorts in v1)")
