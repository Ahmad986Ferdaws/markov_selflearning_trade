"""POST /runs refuses an opted-in agent run whose call ceiling is 0.

AGENT_MAX_CALLS=0 is a valid "never call" ceiling (app/config.py), and with it
allow_agent_call (app/services/runner.py) says no to the very first request,
so the legacy agent answers HOLD on every poll. create_run
(app/api/routes/runs.py) used to report such a run as 200 "running"; it is now
the same 400 "cannot run" refusal a missing key or AGENT_CACHE_ONLY gets,
before any row is written or task started. The missing key is still named
first, the default-off refusal still comes before all of them, and a baseline
run does not care about the ceiling.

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

KEY = "offline-placeholder"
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


def test_an_opted_in_agent_run_with_a_zero_call_ceiling_is_refused_and_nothing_is_stored(
        db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key=KEY, agent_max_calls=0)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert resp.json()["detail"] == ("strategy 'agent' cannot run: AGENT_MAX_CALLS is 0, "
                                     "so every decision would be HOLD.")
    assert KEY not in resp.text
    assert db.query(Run).count() == 0
    assert started == []


def test_a_ceiling_of_one_call_is_enough_to_start_the_run(db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key=KEY, agent_max_calls=1)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 200
    assert resp.json()["status"] == "running"
    rows = db.query(Run).all()
    assert [(r.strategy, r.status) for r in rows] == [("agent", "running")]
    assert started == [rows[0].id]


def test_the_missing_key_is_named_first_when_the_ceiling_is_zero_too(db, started, client_for):
    client = client_for(allow_legacy_agent_api=True, anthropic_api_key="", agent_max_calls=0)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert resp.json()["detail"] == ("strategy 'agent' cannot run: no ANTHROPIC_API_KEY is set, "
                                     "so every decision would be HOLD.")
    assert db.query(Run).count() == 0
    assert started == []


def test_a_baseline_run_does_not_care_about_the_agent_call_ceiling(db, started, client_for):
    client = client_for(agent_max_calls=0)

    resp = client.post("/runs", json=BASELINE_RUN)

    assert resp.status_code == 200
    assert db.query(Run).count() == 1
    assert len(started) == 1


def test_without_the_opt_in_the_cli_only_refusal_still_comes_first(db, started, client_for):
    client = client_for(anthropic_api_key=KEY, agent_max_calls=0)

    resp = client.post("/runs", json=AGENT_RUN)

    assert resp.status_code == 400
    assert "CLI-only" in resp.json()["detail"]
    assert "cannot run" not in resp.json()["detail"]
    assert db.query(Run).count() == 0
    assert started == []
