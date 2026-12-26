"""GET /runs/{id} and GET /runs/{id}/trades read only that run's rows.

Every other route test creates a single run, so list_trades could lose its
`Trade.run_id == run_id` filter, or _last_price its `Snapshot.run_id == run.id`
filter (app/api/routes/runs.py), without a failing test: one run's history
would list every run's trades, and a position would be marked to another run's
quote of the same symbol. Two runs here trade the SAME symbol at different
sizes and are quoted at different prices; a third has no rows at all.

Offline: one in-memory SQLite database behind the get_db_dep override. The
runs are inserted as 'stopped'; no run task is started.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.schemas.trade import TradeIntent
from app.services.ledger import apply_trade

FILL = 100.8        # a BUY quoted at 100.0 fills at 100.8 under the default costs


@pytest.fixture
def client():
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    settings = Settings(_env_file=None)
    for run_id, pct, quote, second in ((1, 10.0, 110.0, 1), (2, 15.0, 90.0, 2)):
        run = Run(id=run_id, status="stopped", watchlist="BTC-USD", trade_symbol="BTC-USD",
                  cash=1000.0)
        db.add(run)
        db.commit()
        apply_trade(db, run, TradeIntent(action="BUY", percentage=pct, symbol="BTC-USD"),
                    100.0, settings)
        db.add(Snapshot(run_id=run_id, symbol="BTC-USD", price=quote, source="test",
                        created_at=datetime(2024, 1, 1, 0, 0, second)))
    db.add(Run(id=3, status="stopped", watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0))
    db.commit()

    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: settings
    yield TestClient(app)
    db.close()


def test_each_runs_trade_history_lists_only_its_own_trades(client):
    listed = {}
    for run_id in (1, 2, 3):
        response = client.get(f"/runs/{run_id}/trades")
        assert response.status_code == 200
        listed[run_id] = [(t["id"], t["intent_percentage"]) for t in response.json()]

    assert listed == {1: [(1, 10.0)], 2: [(2, 15.0)], 3: []}


def test_each_runs_position_is_marked_to_its_own_quote_of_the_shared_symbol(client):
    one, two, three = (client.get(f"/runs/{run_id}").json() for run_id in (1, 2, 3))

    assert one["unrealized_pnl"] == pytest.approx((110.0 - FILL) * (100.0 / FILL))
    assert two["unrealized_pnl"] == pytest.approx((90.0 - FILL) * (150.0 / FILL))
    # run 3 has no snapshot of its own, although two newer BTC-USD snapshots exist
    assert three["unrealized_pnl"] == 0.0
