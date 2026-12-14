"""The OpenAPI schema documents the ApiError bodies of the /runs routes.

Every /runs route raises ApiError (app/api/routes/runs.py): 404 for an
unknown run id on the four /{run_id} routes, 400 on POST /runs for the
deferred dexscreener provider and for strategy "agent" without the opt-in,
503 on the comparison when the benchmark history cannot be fetched.
The generated schema listed only 200 and 422. Each route now declares its
error response with the ErrorResponse model, {"detail": "..."}; nothing about
the behaviour changes.

Offline: the schema is generated in-process, and the one request made is a
404 against an empty in-memory database.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.schemas.runs import ErrorResponse

RUN_ID_OPERATIONS = [
    ("/runs/{run_id}", "get"),
    ("/runs/{run_id}/trades", "get"),
    ("/runs/{run_id}/stop", "post"),
    ("/runs/{run_id}/comparison", "get"),
]
ERROR_REF = "#/components/schemas/ErrorResponse"


@pytest.fixture(scope="module")
def spec() -> dict:
    from app.main import app

    return app.openapi()


def _json_schema(response: dict) -> dict:
    return response["content"]["application/json"]["schema"]


@pytest.mark.parametrize(("path", "method"), RUN_ID_OPERATIONS)
def test_each_run_id_operation_documents_the_404_error_body(spec, path, method):
    responses = spec["paths"][path][method]["responses"]

    expected = {"200", "404", "422"}
    if path == "/runs/{run_id}/comparison":
        expected.add("503")                     # BenchmarkUnavailableError
    assert set(responses) == expected
    assert responses["404"]["description"] == "Unknown run id"
    assert _json_schema(responses["404"]) == {"$ref": ERROR_REF}


def test_the_comparison_documents_the_503_benchmark_unavailable_body(spec):
    responses = spec["paths"]["/runs/{run_id}/comparison"]["get"]["responses"]

    assert responses["503"]["description"] == "The benchmark history could not be fetched"
    assert _json_schema(responses["503"]) == {"$ref": ERROR_REF}


def test_creating_a_run_documents_the_400_refusal_body(spec):
    responses = spec["paths"]["/runs"]["post"]["responses"]

    assert set(responses) == {"200", "400", "422"}
    assert "dexscreener" in responses["400"]["description"]
    assert "ALLOW_LEGACY_AGENT_API" in responses["400"]["description"]
    assert _json_schema(responses["400"]) == {"$ref": ERROR_REF}


def test_the_error_schema_is_a_single_required_detail_string(spec):
    schema = spec["components"]["schemas"]["ErrorResponse"]

    assert set(schema["properties"]) == {"detail"}
    assert schema["properties"]["detail"]["type"] == "string"
    assert schema["required"] == ["detail"]


def test_a_real_404_body_validates_as_the_documented_model():
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings()
    try:
        resp = TestClient(app).get("/runs/999")
    finally:
        app.dependency_overrides.clear()
        db.close()

    assert resp.status_code == 404
    assert set(resp.json()) == set(ErrorResponse.model_fields)
    assert ErrorResponse.model_validate(resp.json()).detail == "Run 999 not found"
