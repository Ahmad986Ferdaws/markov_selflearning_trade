"""app.db's sessions are bound to the module's engine and do not autoflush.

get_session_factory builds `sessionmaker(bind=get_engine(), autoflush=False,
autocommit=False)`. tests/test_exceptions_and_db.py checks that get_db yields a
Session and closes it, but never runs a statement through it, and every route
and runner test substitutes its own sessionmaker, so dropping the bind (every
request of the real app would fail with UnboundExecutionError) or the
autoflush switch changed no test. Each test here points app.db at a throwaway
SQLite file under tmp_path.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

import app.db as db_module
from app.config import Settings
from app.models.entities import Run


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """Point app.db at a throwaway SQLite file, reset its module-level engine
    and session factory, and create the tables."""
    url = f"sqlite:///{tmp_path / 'paper.db'}"
    monkeypatch.setattr(db_module, "get_settings",
                        lambda: Settings(_env_file=None, database_url=url))
    monkeypatch.setattr(db_module, "_engine", None)
    monkeypatch.setattr(db_module, "_SessionLocal", None)
    db_module.init_db()
    engine = db_module.get_engine()
    yield url
    engine.dispose()


def test_a_get_db_session_runs_statements_on_the_module_engine_and_its_commit_is_read_back(fresh_db):
    gen = db_module.get_db()
    session = next(gen)
    assert session.get_bind() is db_module.get_engine()
    assert session.execute(text("select 1")).scalar() == 1

    session.add(Run(watchlist="BTC-USD", trade_symbol="BTC-USD"))
    session.commit()
    gen.close()

    second_gen = db_module.get_db()
    second = next(second_gen)
    try:
        assert second is not session
        rows = second.query(Run).all()
        assert [(row.watchlist, row.trade_symbol) for row in rows] == [("BTC-USD", "BTC-USD")]
    finally:
        second_gen.close()


def test_the_session_factory_is_built_once_and_a_query_does_not_flush_a_pending_row(fresh_db):
    factory = db_module.get_session_factory()
    assert db_module.get_session_factory() is factory

    session = factory()
    try:
        assert session.autoflush is False
        session.add(Run(watchlist="BTC-USD", trade_symbol="BTC-USD"))
        assert session.query(Run).count() == 0      # pending, not flushed by the query
        session.rollback()
        assert session.query(Run).count() == 0
    finally:
        session.close()
