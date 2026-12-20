"""An invalid POST /runs body that cannot be echoed back is still a 422
(app/exceptions.py validation_error_handler, registered in app/main.py).

FastAPI's default 422 body echoes the offending `input`. JSONResponse refuses
NaN and Infinity and cannot encode a lone surrogate, so a body holding one in
an invalid place was a 500. The handler returns FastAPI's own body whenever it
can be encoded and otherwise keeps loc, msg and type, the keys the OpenAPI
schema's HTTPValidationError requires (input and ctx are optional there).

Offline: raw request bodies through TestClient(raise_server_exceptions=False),
an in-memory StaticPool database through dependency overrides and a recorder
in place of start_run_task, so nothing is written and no loop starts.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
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

JSON = {"content-type": "application/json"}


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


def _client(application: FastAPI, db) -> TestClient:
    application.dependency_overrides[get_db_dep] = lambda: db
    application.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    return TestClient(application, raise_server_exceptions=False)


@pytest.mark.parametrize(("body", "loc", "error_type"), [
    ('{"strategy": NaN}', ["body", "strategy"], "literal_error"),
    ('{"watchlist": [Infinity]}', ["body", "watchlist", 0], "string_type"),
    ("[NaN]", ["body"], "model_attributes_type"),
    ('{"strategy": "\\ud800"}', ["body", "strategy"], "string_unicode"),
])
def test_an_invalid_body_that_cannot_be_echoed_is_a_422_without_the_input(body, loc, error_type, db, started):
    resp = _client(app, db).post("/runs", content=body, headers=JSON)

    assert resp.status_code == 422                          # was 500 Internal Server Error
    detail = resp.json()["detail"]
    assert len(detail) == 1
    assert set(detail[0]) == {"loc", "msg", "type"}
    assert detail[0]["loc"] == loc
    assert detail[0]["type"] == error_type
    assert detail[0]["msg"]
    assert db.query(Run).count() == 0
    assert started == []


def test_an_ordinary_invalid_body_gets_fastapis_default_422_byte_for_byte(db, started):
    body = '{"strategy": "x"}'
    default = FastAPI()                                     # no handler of ours registered
    default.include_router(runs_route.router)

    ours = _client(app, db).post("/runs", content=body, headers=JSON)
    theirs = _client(default, db).post("/runs", content=body, headers=JSON)

    assert ours.status_code == theirs.status_code == 422
    assert ours.content == theirs.content
    assert ours.headers["content-type"] == theirs.headers["content-type"]
    assert ours.json()["detail"][0]["input"] == "x"         # the echo is kept when it can be encoded
    assert started == []
