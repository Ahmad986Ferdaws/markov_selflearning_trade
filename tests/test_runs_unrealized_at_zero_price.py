"""GET /runs/{id} and POST /runs/{id}/stop mark a position to a 0.0 quote.

A reported 0.0 price is kept on purpose (app/schemas/snapshot.py,
app/services/ingestion.py), but the two routes tested the last price for
truthiness and _last_price (app/api/routes/runs.py) returned 0.0 for "no
snapshot", so a stored 0.0 quote was read as no quote: a position of 2.0 units
bought at 100.0 reported an unrealized P&L of 0.0 where the mark is -200.0.
_last_price now returns None when the trade symbol has no snapshot.

Offline: in-memory StaticPool database through dependency overrides (cleared
on teardown); request_stop is replaced so no task is touched.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes import runs as runs_route
from app.config import Settings
from app.dependencies import get_db_dep, get_settings_dep
from app.main import app
from app.models.base import Base
from app.models.entities import Run, Snapshot


@pytest.fixture
def db():
    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    # 2.0 units bought at 100.0
    session.add(Run(id=1, strategy="baseline", watchlist="BTC-USD,ETH-USD", trade_symbol="BTC-USD",
                    cash=800.0, starting_cash=1000.0, position_qty=2.0, avg_entry_price=100.0,
                    status="running"))
    session.commit()
    yield session
    session.close()


@pytest.fixture
def client(db, monkeypatch):
    monkeypatch.setattr(runs_route, "request_stop", lambda run_id, **kwargs: None)
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    yield TestClient(app)
    app.dependency_overrides.clear()


def _quote(db, price: float, minute: int, symbol: str = "BTC-USD") -> None:
    db.add(Snapshot(run_id=1, symbol=symbol, price=price, volume=1.0, source="test",
                    created_at=datetime(2026, 1, 5, 12, minute, 0)))
    db.commit()


def test_get_run_marks_the_position_to_a_zero_quote(db, client):
    _quote(db, 0.0, minute=0)

    body = client.get("/runs/1").json()

    assert body["position_qty"] == 2.0
    assert body["unrealized_pnl"] == -200.0                 # (0.0 - 100.0) * 2.0; was 0.0


def test_stop_run_marks_the_position_to_a_zero_quote(db, client):
    _quote(db, 0.0, minute=0)

    body = client.post("/runs/1/stop").json()

    assert body["status"] == "stopped"
    assert body["unrealized_pnl"] == -200.0


def test_a_newer_zero_quote_wins_over_an_older_priced_one(db, client):
    _quote(db, 50.0, minute=0)
    _quote(db, 0.0, minute=1)

    assert client.get("/runs/1").json()["unrealized_pnl"] == -200.0     # not -100.0 off the 50.0
    assert client.post("/runs/1/stop").json()["unrealized_pnl"] == -200.0


def test_with_no_snapshot_of_the_trade_symbol_the_unrealized_pnl_is_still_zero(db, client):
    _quote(db, 0.0, minute=0, symbol="ETH-USD")             # another symbol's quote is not used

    assert client.get("/runs/1").json()["unrealized_pnl"] == 0.0
    assert client.post("/runs/1/stop").json()["unrealized_pnl"] == 0.0
