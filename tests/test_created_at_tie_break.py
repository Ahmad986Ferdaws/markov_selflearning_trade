"""Rows that share a created_at second are ordered by primary key.

created_at is server_default=func.now(), which SQLite stores at one-second
resolution, so rows written within one second tie. Three legacy queries
ordered by created_at alone: the trades listing, _last_price (newest first)
and the comparison replay. _last_price then returned the OLDEST snapshot of
the newest second, marking a position to a stale price. Each query now breaks
the tie by id.

Offline: a shared in-memory StaticPool database behind the dependency
overrides; the benchmark download and the regime lookup are replaced, so
nothing is fetched. created_at is written explicitly so the tie is exact.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.services.regime import RegimeFeature

SAME_SECOND = datetime(2026, 1, 5, 12, 0, 0)


@pytest.fixture
def api():
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    settings = Settings(_env_file=None)
    db.add(Run(id=1, strategy="baseline", watchlist="BTC-USD", trade_symbol="BTC-USD",
               cash=1000.0, starting_cash=1000.0, status="stopped"))
    db.commit()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: settings
    try:
        yield SimpleNamespace(client=TestClient(app), db=db, settings=settings)
    finally:
        app.dependency_overrides.clear()
        db.close()


def _add_three_same_second_snapshots(db) -> None:
    for snapshot_id, price in ((1, 1.0), (2, 2.0), (3, 3.0)):
        db.add(Snapshot(id=snapshot_id, run_id=1, symbol="BTC-USD", price=price, volume=1.0,
                        source="test", created_at=SAME_SECOND))
    db.commit()


def test_trades_of_one_second_are_listed_in_id_order(api):
    for trade_id in (3, 1, 2):
        api.db.add(Trade(id=trade_id, run_id=1, symbol="BTC-USD", intent_action="HOLD",
                         intent_percentage=0.0, enforced_action="HOLD", enforced_percentage=0.0,
                         created_at=SAME_SECOND))
    api.db.commit()

    resp = api.client.get("/runs/1/trades")

    assert resp.status_code == 200
    rows = resp.json()
    assert {row["created_at"] for row in rows} == {"2026-01-05T12:00:00+00:00"}
    assert [row["id"] for row in rows] == [1, 2, 3]


def test_last_price_is_the_newest_snapshot_of_the_newest_second(api):
    from app.api.routes.runs import _last_price

    _add_three_same_second_snapshots(api.db)

    assert _last_price(api.db, api.db.get(Run, 1)) == 3.0     # was 1.0: the oldest of the tie


def test_comparison_replays_same_second_snapshots_in_id_order(api, monkeypatch):
    from app.services import comparison

    _add_three_same_second_snapshots(api.db)
    replayed: list[list[tuple[int, float]]] = []
    feature = RegimeFeature(state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0})

    def record_lookup(snapshots, _history, _settings):
        replayed.append([(snap.id, snap.price) for snap in snapshots])
        return {SAME_SECOND.date(): feature}

    monkeypatch.setattr(comparison, "fetch_daily_history",
                        lambda *_a, **_k: pd.DataFrame({"Close": [1.0, 2.0]}))
    monkeypatch.setattr(comparison, "_build_regime_lookup", record_lookup)

    report = comparison.run_comparison(api.db, 1, api.settings)

    assert replayed == [[(1, 1.0), (2, 2.0), (3, 3.0)]]
    assert report.snapshot_count == 3
