"""A run id outside the signed 64-bit range is a 422, not a 500.

The four /runs/{run_id} routes (app/api/routes/runs.py) declared a plain
`run_id: int`, so a path such as /runs/9223372036854775808 reached
`db.get(Run, run_id)` and SQLite raised OverflowError: an unhandled 500. The
parameter is now bounded to what the INTEGER primary key can hold. Ids inside
the range that match no row, including 0 and negative ones, keep the JSON 404.

Offline: a shared in-memory StaticPool database behind the dependency
overrides; no run exists, so nothing is started or stopped.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base

ROUTES = [
    ("GET", "/runs/{n}"),
    ("GET", "/runs/{n}/trades"),
    ("POST", "/runs/{n}/stop"),
    ("GET", "/runs/{n}/comparison"),
]
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


@pytest.fixture
def client():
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
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()
        db.close()


@pytest.mark.parametrize(("method", "path"), ROUTES)
@pytest.mark.parametrize("n", [INT64_MAX + 1, 99999999999999999999999, INT64_MIN - 1])
def test_a_run_id_outside_the_int64_range_is_a_422(client, method, path, n):
    resp = client.request(method, path.format(n=n))

    assert resp.status_code == 422                          # was an OverflowError from SQLite: a 500
    [error] = resp.json()["detail"]
    assert error["loc"] == ["path", "run_id"]


@pytest.mark.parametrize(("method", "path"), ROUTES)
@pytest.mark.parametrize("n", [INT64_MAX, INT64_MIN, 0, -1])
def test_an_unknown_run_id_inside_the_range_is_still_the_json_404(client, method, path, n):
    resp = client.request(method, path.format(n=n))

    assert resp.status_code == 404
    assert resp.json() == {"detail": f"Run {n} not found"}
