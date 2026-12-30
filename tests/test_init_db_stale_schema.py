"""init_db fails with one clear error when the database predates a mapped column.

Base.metadata.create_all never alters an existing table, so a SQLite file
written before runs.starting_cash was mapped let the app start and then
answered every route with 'no such column: runs.starting_cash'. init_db now
compares each mapped table with the live one and raises StaleSchemaError
naming the table and the missing columns. Extra columns in the file are fine;
there is no migration (the file is regenerable by policy).
"""

from __future__ import annotations

import sqlite3

import pytest
from sqlalchemy import inspect
from sqlalchemy.exc import SQLAlchemyError

from app import db as db_module
from app.config import get_settings

OLD_RUNS_TABLE = """
CREATE TABLE runs (
    id INTEGER NOT NULL PRIMARY KEY AUTOINCREMENT,
    strategy VARCHAR(32) NOT NULL,
    ingestion_provider VARCHAR(32) NOT NULL,
    status VARCHAR(32) NOT NULL,
    watchlist TEXT NOT NULL,
    trade_symbol VARCHAR(64) NOT NULL,
    cash FLOAT NOT NULL,
    position_qty FLOAT NOT NULL,
    avg_entry_price FLOAT NOT NULL,
    realized_pnl FLOAT NOT NULL,
    created_at DATETIME DEFAULT (CURRENT_TIMESTAMP) NOT NULL
)
"""


@pytest.fixture
def db_file(tmp_path, monkeypatch):
    path = tmp_path / "paper.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path}")
    get_settings.cache_clear()
    monkeypatch.setattr(db_module, "_engine", None)
    monkeypatch.setattr(db_module, "_SessionLocal", None)
    yield path
    if db_module._engine is not None:
        db_module._engine.dispose()


def _execute(path, statement: str) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.execute(statement)
        conn.commit()
    finally:
        conn.close()


def test_a_runs_table_from_before_starting_cash_is_refused_by_name(db_file):
    _execute(db_file, OLD_RUNS_TABLE)
    with pytest.raises(db_module.StaleSchemaError,
                       match=r"table 'runs' lacks column\(s\) starting_cash") as excinfo:
        db_module.init_db()
    message = str(excinfo.value)
    assert "the database predates this version" in message
    assert "delete it (or point DATABASE_URL elsewhere) and start again" in message
    assert "\n" not in message                      # one line, for a CLI to print as is
    assert str(db_file) not in message              # the URL is not repeated


def test_a_fresh_file_passes_and_so_does_a_second_init_db(db_file):
    db_module.init_db()
    db_module.init_db()
    assert set(inspect(db_module.get_engine()).get_table_names()) == {"runs", "snapshots", "trades"}


def test_an_extra_column_in_the_file_is_fine(db_file):
    db_module.init_db()
    db_module.get_engine().dispose()
    _execute(db_file, "ALTER TABLE runs ADD COLUMN note TEXT")
    db_module.init_db()
    columns = {col["name"] for col in inspect(db_module.get_engine()).get_columns("runs")}
    assert "note" in columns and "starting_cash" in columns


def test_the_error_is_a_sqlalchemy_error():
    error = db_module.StaleSchemaError("table 'runs' lacks column(s) starting_cash")
    assert isinstance(error, SQLAlchemyError)
