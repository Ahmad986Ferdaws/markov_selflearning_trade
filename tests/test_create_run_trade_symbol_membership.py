"""A trade_symbol outside the watchlist is a standard validation error.

create_run used to raise ApiError(..., 422) for it, which answers
``{"detail": "<string>"}`` while the OpenAPI schema documents every 422 on
POST /runs as HTTPValidationError (``detail`` is a list of error objects). The
check now lives on CreateRunRequest, so the body has the documented shape.

Offline: start_run_task is replaced by a recorder and the database is an
in-memory SQLite, so no polling task starts and yfinance is never reached.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.schemas.runs import CreateRunRequest


@pytest.fixture
def api(monkeypatch):
    from app.api.routes import runs as runs_module
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    started: list[int] = []
    monkeypatch.setattr(runs_module, "start_run_task",
                        lambda run_id, settings: started.append(run_id))
    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    return SimpleNamespace(client=TestClient(app), db=db, started=started, app=app)


def test_a_trade_symbol_outside_the_watchlist_is_a_422_with_a_list_detail(api):
    resp = api.client.post("/runs", json={"watchlist": ["ETH-USD"], "trade_symbol": "BTC-USD"})
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert isinstance(detail, list)                     # HTTPValidationError, not a bare string
    assert "not in the watchlist" in detail[0]["msg"]
    assert "'BTC-USD'" in detail[0]["msg"]
    assert {"loc", "msg", "type"} <= set(detail[0])
    assert api.db.query(Run).count() == 0               # nothing was created
    assert api.started == []                            # and nothing was started


def test_the_422_has_the_shape_the_openapi_schema_documents_for_the_route(api):
    documented = api.app.openapi()["paths"]["/runs"]["post"]["responses"]["422"]
    assert documented["content"]["application/json"]["schema"]["$ref"].endswith("/HTTPValidationError")


def test_the_schema_itself_refuses_a_trade_symbol_it_would_never_poll():
    with pytest.raises(ValidationError, match="trade_symbol 'BTC-USD' is not in the watchlist"):
        CreateRunRequest(watchlist=["ETH-USD"], trade_symbol="BTC-USD")


def test_membership_is_checked_on_the_stripped_symbols():
    body = CreateRunRequest(watchlist=[" ETH-USD", "BTC-USD "], trade_symbol=" BTC-USD ")
    assert (body.watchlist, body.trade_symbol) == (["ETH-USD", "BTC-USD"], "BTC-USD")


def test_a_trade_symbol_in_the_watchlist_still_creates_the_run(api):
    resp = api.client.post("/runs", json={"watchlist": ["ETH-USD", "BTC-USD"],
                                          "trade_symbol": "BTC-USD"})
    assert resp.status_code == 200
    body = resp.json()
    assert (body["trade_symbol"], body["watchlist"]) == ("BTC-USD", ["ETH-USD", "BTC-USD"])
    [row] = api.db.query(Run).all()
    assert (row.trade_symbol, row.watchlist) == ("BTC-USD", "ETH-USD,BTC-USD")
    assert api.started == [row.id]


def test_without_a_trade_symbol_the_first_watchlist_entry_is_still_traded(api):
    resp = api.client.post("/runs", json={"watchlist": ["ETH-USD", "BTC-USD"]})
    assert resp.status_code == 200
    assert resp.json()["trade_symbol"] == "ETH-USD"


def test_the_membership_422_now_precedes_the_agent_and_dexscreener_400s(api):
    # validation runs before the route body, so a request that violates both
    # is answered with the validation error
    for extra in ({"strategy": "agent"}, {"ingestion_provider": "dexscreener"}):
        resp = api.client.post("/runs", json={"watchlist": ["ETH-USD"],
                                              "trade_symbol": "BTC-USD", **extra})
        assert resp.status_code == 422
        assert "not in the watchlist" in resp.json()["detail"][0]["msg"]
    assert api.db.query(Run).count() == 0
