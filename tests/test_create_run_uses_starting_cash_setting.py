"""POST /runs opens the run with the configured STARTING_CASH, not Run's default.

app/api/routes/runs.py passes `cash=settings.starting_cash` to Run(...). The
column default is 1000.0 and so is Settings().starting_cash, so with default
settings a dropped keyword changed nothing any test could see; on a
STARTING_CASH=2500 server the run would open with 1000 in cash while its
starting_cash said 2500, and the comparison's returns would be measured
against the wrong base. Offline: an in-memory database, and start_run_task is
a no-op, so no polling task starts and yfinance is never reached.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run

STARTING_CASH = 2500.0


@pytest.fixture
def api(monkeypatch):
    from app.api.routes import runs as runs_module
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    monkeypatch.setattr(runs_module, "start_run_task", lambda *args, **kwargs: None)
    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    settings = Settings(_env_file=None, starting_cash=STARTING_CASH)
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: settings
    try:
        yield TestClient(app), db
    finally:
        app.dependency_overrides.clear()
        db.close()
        engine.dispose()


def test_a_created_run_opens_with_the_configured_starting_cash(api):
    client, db = api
    assert Run.__table__.c.cash.default.arg != STARTING_CASH     # premise: not the column default

    resp = client.post("/runs", json={"strategy": "baseline", "ingestion_provider": "yfinance",
                                      "watchlist": ["BTC-USD"]})

    assert resp.status_code == 200
    body = resp.json()
    assert body["cash"] == STARTING_CASH

    db.expire_all()
    row = db.get(Run, body["id"])
    assert (row.cash, row.starting_cash) == (STARTING_CASH, STARTING_CASH)

    fetched = client.get(f"/runs/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["cash"] == STARTING_CASH
