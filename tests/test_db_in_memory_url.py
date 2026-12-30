"""An in-memory DATABASE_URL shares one connection across threads.

get_engine built every SQLite engine with the default pool. For `sqlite://`
and `sqlite:///:memory:` that is a SingletonThreadPool: one private, empty
database per thread. init_db() runs on the event-loop thread and the sync
routes on worker threads, so GET /runs/{id} answered 500 'no such table:
runs'. An in-memory URL now gets a StaticPool; a file URL keeps its pool.
"""

from __future__ import annotations

import threading

import pytest
from sqlalchemy.pool import StaticPool

from app import db as db_module
from app.config import get_settings
from app.models.entities import Run


@pytest.fixture
def database_url(monkeypatch):
    engines = []

    def use(url: str):
        monkeypatch.setenv("DATABASE_URL", url)
        get_settings.cache_clear()
        monkeypatch.setattr(db_module, "_engine", None)
        monkeypatch.setattr(db_module, "_SessionLocal", None)
        engines.append(db_module.get_engine())
        return engines[-1]

    yield use
    for engine in engines:
        engine.dispose()


@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///:memory:"])
def test_a_worker_thread_sees_the_tables_and_rows_of_an_in_memory_database(database_url, url):
    engine = database_url(url)
    assert isinstance(engine.pool, StaticPool)
    db_module.init_db()
    db = db_module.get_session_factory()()
    try:
        db.add(Run(id=7))
        db.commit()
    finally:
        db.close()

    seen, errors = [], []

    def read_on_another_thread():
        try:
            other = db_module.get_session_factory()()
            try:
                seen.append(other.get(Run, 7).id)
            finally:
                other.close()
        except Exception as exc:  # reported on the test thread below
            errors.append(exc)

    worker = threading.Thread(target=read_on_another_thread)
    worker.start()
    worker.join(5)
    assert not worker.is_alive()
    assert errors == []
    assert seen == [7]


def test_a_file_database_keeps_the_default_pool(database_url, tmp_path):
    engine = database_url(f"sqlite:///{tmp_path}/paper.db")
    assert not isinstance(engine.pool, StaticPool)
