"""The OpenAPI 400 of POST /runs names every reason create_run refuses for.

_REFUSED (app/api/routes/runs.py) is the description the generated schema
shows for that 400. It still read "or an opted-in agent run with no key"
after the AGENT_CACHE_ONLY refusal was added, and the existing check
(tests/test_openapi_error_responses.py) only looks for "dexscreener" and
"ALLOW_LEGACY_AGENT_API". Here each refusal is driven through the route and
the setting or provider its body names must appear in the description.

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
DEXSCREENER_RUN = {"strategy": "baseline", "ingestion_provider": "dexscreener",
                   "watchlist": ["BTC-USD"]}

# (what the refusal's body names, request body, settings that reach it)
REFUSALS = [
    ("dexscreener", DEXSCREENER_RUN, {}),
    ("ALLOW_LEGACY_AGENT_API", AGENT_RUN, {"anthropic_api_key": KEY}),
    ("ANTHROPIC_API_KEY", AGENT_RUN, {"allow_legacy_agent_api": True, "anthropic_api_key": ""}),
    ("AGENT_CACHE_ONLY", AGENT_RUN, {"allow_legacy_agent_api": True, "anthropic_api_key": KEY,
                                     "agent_cache_only": True}),
]


def _description() -> str:
    return app.openapi()["paths"]["/runs"]["post"]["responses"]["400"]["description"]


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


def test_the_400_description_names_the_provider_and_the_three_settings():
    description = _description()

    for name in ("dexscreener", "ALLOW_LEGACY_AGENT_API", "ANTHROPIC_API_KEY", "AGENT_CACHE_ONLY"):
        assert name in description


@pytest.mark.parametrize(("named", "body", "settings"), REFUSALS, ids=[r[0] for r in REFUSALS])
def test_each_refusal_create_run_answers_is_covered_by_the_description(
        db, started, client_for, named, body, settings):
    resp = client_for(**settings).post("/runs", json=body)

    assert resp.status_code == 400
    assert named in resp.json()["detail"]
    assert named in _description()
    assert db.query(Run).count() == 0
    assert started == []
