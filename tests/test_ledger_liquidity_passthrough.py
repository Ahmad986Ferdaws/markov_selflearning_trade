"""apply_trade hands its liquidity figure to the guard.

The liquidity floor is a hook for providers that report liquidity: the shipped
yfinance path supplies no figure, so the guard does not fire there. The ledger's
`liquidity_usd` argument is that hook, and the existing liquidity tests call
enforce_decision directly, so a ledger that dropped the figure on the way to the
guard stayed green. These pin the pass-through: below the floor is a recorded
HOLD that moves nothing, at the floor and with no figure the BUY fills.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Trade
from app.schemas.trade import TradeIntent
from app.services.ledger import apply_trade


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()
    engine.dispose()


def _run(db) -> Run:
    run = Run(id=1, cash=1000.0, position_qty=0.0, avg_entry_price=0.0, realized_pnl=0.0)
    db.add(run)
    db.commit()
    return run


def _buy_ten_percent() -> TradeIntent:
    return TradeIntent(action="BUY", percentage=10.0, symbol="BTC-USD")


def test_liquidity_below_the_floor_is_a_recorded_hold_that_moves_nothing(db):
    run = _run(db)
    settings = Settings(_env_file=None)

    trade = apply_trade(db, run, _buy_ten_percent(), 100.0, settings, liquidity_usd=49_999.5)

    assert trade.enforced_action == "HOLD"
    assert trade.quantity == 0.0
    assert trade.fees_paid == 0.0
    assert trade.guard_note == "liquidity 49999.50 < floor 50000.00"
    assert run.cash == 1000.0
    assert run.position_qty == 0.0
    assert db.query(Trade).count() == 1


def test_liquidity_exactly_at_the_floor_fills(db):
    run = _run(db)
    settings = Settings(_env_file=None)

    trade = apply_trade(db, run, _buy_ten_percent(), 100.0, settings, liquidity_usd=50_000.0)

    assert trade.enforced_action == "BUY"
    assert trade.guard_note is None
    assert run.cash == pytest.approx(900.0)


def test_no_liquidity_figure_fills_the_same_way(db):
    run = _run(db)
    settings = Settings(_env_file=None)

    trade = apply_trade(db, run, _buy_ten_percent(), 100.0, settings)

    assert trade.enforced_action == "BUY"
    assert trade.guard_note is None
    assert run.cash == pytest.approx(900.0)
