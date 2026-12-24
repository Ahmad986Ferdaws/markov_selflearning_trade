"""POST /runs refuses an opted-in agent run that could only ever HOLD.

With ALLOW_LEGACY_AGENT_API=true but no ANTHROPIC_API_KEY, or with
AGENT_CACHE_ONLY=true (the legacy agent has no response cache), every decision
of the run is a HOLD (app/services/agent.py). create_run
(app/api/routes/runs.py) used to answer 200 "running" for such a run; it is now
a 400 that names the reason, before any row is written or task started. The
default-off refusal still comes first and a baseline run needs no key.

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

KEY = "offline-placeholder-key"
AGENT_RUN = {"strategy": "agent", "ingestion_provider": "yfinance", "watchlist": ["BTC-USD"]}
BASELINE_RUN = {"strategy": "baseline", "ingestion_provider": "yfinance", "watchlist": ["BTC-USD"]}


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
    monkeypatch.setattr(runs_route, "start_run_task",
                        lambda run_id, settings, **kwargs: calls.append(run_id))
    return calls


@pytest.fixture
def client_for(db):
    def make(**settings) -> TestClient:
        app.dependency_overrides[get_db_dep] = lambda: db
        app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None, **settings)
        return TestClient(app)

    yield make
    app.dependency_overrides.clear()


def test_an_opted_in_agent_run_without_a_key_is_refused_and_nothing_is_stored(db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key="")

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert resp.json()["detail"] == ("strategy 'agent' cannot run: no ANTHROPIC_API_KEY is set, "
                                     "so every decision would be HOLD.")
    assert db.query(Run).count() == 0
    assert started == []


def test_an_opted_in_agent_run_in_cache_only_mode_is_refused_without_echoing_the_key(
        db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key=KEY, agent_cache_only=True)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert resp.json()["detail"] == ("strategy 'agent' cannot run: AGENT_CACHE_ONLY is set and the "
                                     "legacy agent has no response cache, so every decision would be HOLD.")
    assert KEY not in resp.text
    assert db.query(Run).count() == 0
    assert started == []


def test_the_missing_key_is_named_first_when_cache_only_is_set_too(db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key="", agent_cache_only=True)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert "ANTHROPIC_API_KEY" in resp.json()["detail"]
    assert "AGENT_CACHE_ONLY" not in resp.json()["detail"]
    assert started == []


def test_an_opted_in_agent_run_with_a_key_is_stored_and_started_once(db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key=KEY)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 200
    rows = db.query(Run).all()
    assert [(r.strategy, r.status) for r in rows] == [("agent", "running")]
    assert started == [rows[0].id]


def test_a_baseline_run_still_needs_no_key(db, started, client_for):
    client = client_for(anthropic_api_key="", agent_cache_only=True)

    resp = client.post("/runs", json=BASELINE_RUN)

    assert resp.status_code == 200
    assert db.query(Run).count() == 1
    assert len(started) == 1


def test_without_the_opt_in_the_cli_only_refusal_is_still_the_answer(db, started, client_for):
    client = client_for(anthropic_api_key="")

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert "CLI-only" in resp.json()["detail"]
    assert "cannot run" not in resp.json()["detail"]
    assert db.query(Run).count() == 0
    assert started == []
