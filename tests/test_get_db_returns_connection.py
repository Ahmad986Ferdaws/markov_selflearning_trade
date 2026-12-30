"""get_db must hand its connection back to the pool, on success and on failure.

`app.db.get_db` is the dependency behind every route. Its `finally: db.close()`
is what returns the pooled connection once a request is over. The older test in
tests/test_exceptions_and_db.py never runs a query, so its session never holds
a connection and the test passes with or without the close. Here the session
runs a query first, and the pool's checked-out count is the witness.

A file database is used on purpose: an in-memory SQLite engine has no QueuePool
to count.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

import app.db as db_module
from app.config import Settings


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """app.db pointed at a throwaway SQLite file, with its tables created."""
    url = f"sqlite:///{tmp_path / 'paper.db'}"
    monkeypatch.setattr(
        db_module, "get_settings", lambda: Settings(_env_file=None, database_url=url)
    )
    monkeypatch.setattr(db_module, "_engine", None)
    monkeypatch.setattr(db_module, "_SessionLocal", None)
    db_module.init_db()
    eng = db_module.get_engine()
    yield eng
    eng.dispose()


def test_get_db_returns_its_connection_when_the_request_ends_normally(engine):
    gen = db_module.get_db()
    session = next(gen)
    assert session.execute(text("select 1")).scalar() == 1
    assert engine.pool.checkedout() == 1          # the session now holds a connection

    with pytest.raises(StopIteration):
        next(gen)                                 # the request is over

    assert engine.pool.checkedout() == 0


def test_get_db_returns_its_connection_when_the_route_raises(engine):
    gen = db_module.get_db()
    session = next(gen)
    assert session.execute(text("select 1")).scalar() == 1
    assert engine.pool.checkedout() == 1

    with pytest.raises(RuntimeError, match="route failed"):
        gen.throw(RuntimeError("route failed"))   # a failing request

    assert engine.pool.checkedout() == 0
