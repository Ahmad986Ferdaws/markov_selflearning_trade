"""enforce_decision refuses to act on a price that is not a positive, finite number.

The guard (app/services/guards.py) never looked at `price`, so a BUY or SELL
at 0.0, a negative price, NaN or +/-inf passed. In the ledger a negative
price then booked a negative quantity, a short position that
docs/03-risk-guards.md rules out ("No shorts in v1"), and a 0.0 price
divided by zero. Any non-HOLD intent at such a price is now reduced to HOLD
with a guard note; a HOLD intent is unchanged.

Offline: plain function calls and one in-memory SQLite database.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Trade
from app.schemas.trade import TradeIntent
from app.services.guards import enforce_decision
from app.services.ledger import apply_trade

BAD_PRICES = [0.0, -5.0, float("nan"), float("inf"), float("-inf")]


def _enforce(action: str, price: float, *, pct: float = 10.0, qty: float = 0.0):
    return enforce_decision(TradeIntent(action=action, percentage=pct, symbol="BTC-USD"),
                            cash=1_000.0, position_qty=qty, price=price,
                            liquidity_usd=None, settings=Settings())


@pytest.mark.parametrize("price", BAD_PRICES)
@pytest.mark.parametrize(("action", "qty"), [("BUY", 0.0), ("SELL", 1.0)])
def test_a_buy_or_sell_at_an_invalid_price_is_held_with_a_note(action, qty, price):
    out = _enforce(action, price, qty=qty)
    assert (out.action, out.percentage) == ("HOLD", 0.0)
    assert "invalid price" in out.guard_note
    assert out.guard_note.startswith(f"reject {action}:")


@pytest.mark.parametrize("price", BAD_PRICES)
def test_a_hold_intent_at_an_invalid_price_stays_a_plain_hold(price):
    out = _enforce("HOLD", price, pct=0.0)
    assert (out.action, out.percentage, out.guard_note) == ("HOLD", 0.0, None)


@pytest.mark.parametrize(("action", "qty"), [("BUY", 0.0), ("SELL", 1.0)])
def test_a_small_positive_price_still_passes(action, qty):
    out = _enforce(action, 0.01, qty=qty)
    assert (out.action, out.percentage, out.guard_note) == (action, 10.0, None)


def test_apply_trade_books_nothing_for_a_buy_at_a_negative_price():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    try:
        run = Run(cash=1000.0, starting_cash=1000.0, position_qty=0.0,
                  trade_symbol="BTC-USD", watchlist="BTC-USD")
        db.add(run)
        db.commit()
        db.refresh(run)

        trade = apply_trade(db, run, TradeIntent(action="BUY", percentage=10.0, symbol="BTC-USD"),
                            price=-5.0, settings=Settings())

        db.refresh(run)
        assert run.position_qty == 0.0                      # was -19.84: a short position
        assert run.cash == 1000.0
        rows = db.query(Trade).all()
        assert len(rows) == 1 and rows[0].id == trade.id
        assert (rows[0].intent_action, rows[0].enforced_action) == ("BUY", "HOLD")
        assert (rows[0].quantity, rows[0].fees_paid) == (0.0, 0.0)
        assert "invalid price" in rows[0].guard_note
    finally:
        db.close()
