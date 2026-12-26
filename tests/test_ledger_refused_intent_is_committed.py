"""apply_trade commits what it books: a second session sees the row.

Every other ledger test reads the Trade row back through the session that
wrote it, which sees its own flush, so the `db.commit()` calls in
app/services/ledger.py could be removed with the suite green. The run loop
closes its session after every poll, which rolls an uncommitted row back: the
audit trail of guard-refused intents (GET /runs/{id}/trades shows guard_note)
would be empty, and a filled BUY would vanish with its cash movement.

A file-backed SQLite database is used on purpose: an in-memory engine shares
one connection, so a "second session" there would not be a second connection.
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
def factory(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'ledger.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine)
    engine.dispose()


def _run(db) -> Run:
    run = Run(cash=1000.0, starting_cash=1000.0)
    db.add(run)
    db.commit()
    return run


def test_a_guard_refused_sell_is_visible_to_a_new_session(factory):
    db = factory()
    try:
        trade = apply_trade(db, _run(db), TradeIntent(action="SELL", percentage=50, symbol="BTC-USD"),
                            100.0, Settings(_env_file=None))
        assert trade is not None
        assert trade.enforced_action == "HOLD"
        assert "no position" in trade.guard_note
    finally:
        db.close()                       # the run loop closes its session after every poll

    with factory() as other:
        rows = other.query(Trade).all()
        assert len(rows) == 1
        assert (rows[0].intent_action, rows[0].enforced_action) == ("SELL", "HOLD")
        assert "no position" in rows[0].guard_note


def test_a_filled_buy_and_its_cash_movement_are_visible_to_a_new_session(factory):
    db = factory()
    try:
        run = _run(db)
        run_id = run.id
        trade = apply_trade(db, run, TradeIntent(action="BUY", percentage=10, symbol="BTC-USD"),
                            100.0, Settings(_env_file=None))
        assert trade is not None
    finally:
        db.close()

    with factory() as other:
        rows = other.query(Trade).all()
        assert len(rows) == 1
        assert (rows[0].intent_action, rows[0].enforced_action) == ("BUY", "BUY")
        assert other.get(Run, run_id).cash == pytest.approx(900.0)
