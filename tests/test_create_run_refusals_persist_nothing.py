"""A refused POST /runs writes no Run row and starts no run task.

create_run (app/api/routes/runs.py) refuses strategy 'agent' without
ALLOW_LEGACY_AGENT_API and the deferred 'dexscreener' provider BEFORE
db.add/commit and before start_run_task. The existing tests only check the
status and message, so moving either refusal below the commit would still
return 400 while leaving a 'running' row the runner would pick up. These pin
that a refusal persists nothing and schedules nothing, with a positive control
showing the recorder and row count do see an accepted run.

Offline: in-memory StaticPool database through dependency overrides (cleared
on teardown) and start_run_task replaced by a recorder, so no loop starts.
"""

from __future__ import annotations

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
from app.models.entities import Run


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


@pytest.fixture
def started(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(runs_route, "start_run_task", lambda run_id, settings: calls.append(run_id))
    return calls


@pytest.fixture
def client_for(db):
    def make(settings: Settings) -> TestClient:
        app.dependency_overrides[get_db_dep] = lambda: db
        app.dependency_overrides[get_settings_dep] = lambda: settings
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


@pytest.mark.parametrize(("body", "message"), [
    ({"strategy": "agent", "ingestion_provider": "yfinance", "watchlist": ["BTC-USD"]}, "CLI-only"),
    ({"strategy": "baseline", "ingestion_provider": "dexscreener", "watchlist": ["BTC-USD"]}, "deferred"),
])
def test_a_refused_create_run_writes_no_row_and_starts_no_task(db, started, client_for, body, message):
    client = client_for(Settings(_env_file=None, anthropic_api_key="sk-would-be-spent"))

    resp = client.post("/runs", json=body)

    assert resp.status_code == 400
    assert message in resp.text
    assert db.query(Run).count() == 0
    assert started == []


def test_an_allowed_agent_run_is_persisted_and_started_once(db, started, client_for):
    client = client_for(Settings(_env_file=None, anthropic_api_key="sk-would-be-spent",
                                 allow_legacy_agent_api=True))

    resp = client.post("/runs", json={"strategy": "agent", "ingestion_provider": "yfinance",
                                      "watchlist": ["BTC-USD"]})

    assert resp.status_code == 200
    rows = db.query(Run).all()
    assert [(r.strategy, r.status) for r in rows] == [("agent", "running")]
    assert started == [rows[0].id]
