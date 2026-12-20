"""The POST /runs refusal describes the agent's real spending limit.

The 400 for strategy "agent" (app/api/routes/runs.py) said the web API would
spend the server's key "with no budget ceiling". The run loop has been capped
at AGENT_MAX_CALLS provider requests per run since then; what is unbounded is
the number of runs. The refusal itself is unchanged and still fails closed.

Offline: the request is refused before any run is created or started.
"""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run


def test_the_agent_refusal_names_the_per_run_cap_and_the_opt_in():
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    try:
        resp = TestClient(app).post("/runs", json={
            "strategy": "agent", "ingestion_provider": "yfinance", "watchlist": ["BTC-USD"]})
        runs_created = db.query(Run).count()
    finally:
        app.dependency_overrides.clear()
        db.close()

    assert resp.status_code == 400
    assert runs_created == 0
    assert "AGENT_MAX_CALLS caps each run, not the number of runs" in resp.text
    assert "ALLOW_LEGACY_AGENT_API" in resp.text
    assert "no budget ceiling" not in resp.text
