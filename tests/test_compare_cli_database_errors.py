"""compare-cli reports an unusable database in one line and exits 1.

init_db() and the session were built with no handler, and only ValueError was
caught around run_comparison, so a DATABASE_URL that cannot be parsed, opened
or read ended in a SQLAlchemy traceback. Only the first line of the error is
printed (the later lines of a DBAPI error carry the SQL and its parameters),
and never the URL itself, which can hold a password.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import ArgumentError, OperationalError
from sqlalchemy.orm import sessionmaker

from app import db as db_module
from app.cli import compare as cli
from app.config import get_settings
from app.models.base import Base

OPEN = "cannot open the database (DATABASE_URL): "
READ = "cannot read the database (DATABASE_URL): "


@pytest.fixture
def real_database_url(monkeypatch):
    """Point the real get_settings/init_db at a URL; nothing is patched on the CLI."""
    def use(url: str) -> None:
        monkeypatch.setenv("DATABASE_URL", url)
        get_settings.cache_clear()
        monkeypatch.setattr(db_module, "_engine", None)
        monkeypatch.setattr(db_module, "_SessionLocal", None)

    yield use
    if db_module._engine is not None:
        db_module._engine.dispose()


def test_a_url_that_cannot_be_parsed_is_one_line_and_exit_1(monkeypatch, capsys):
    def init_db(**kwargs):
        raise ArgumentError("Could not parse SQLAlchemy URL from given URL string")

    monkeypatch.setattr(cli, "init_db", init_db)
    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == OPEN + "Could not parse SQLAlchemy URL from given URL string\n"
    assert captured.out == ""


def test_a_sqlite_file_in_a_missing_directory_is_one_line_and_exit_1(
        real_database_url, tmp_path, capsys):
    real_database_url(f"sqlite:///{tmp_path}/nodir/paper.db")
    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == OPEN + "(sqlite3.OperationalError) unable to open database file\n"
    assert captured.out == ""


def test_a_query_error_is_one_line_without_the_sql_and_the_session_is_closed(
        monkeypatch, capsys):
    closed = []

    class Session:
        def close(self):
            closed.append(True)

    def run_comparison(*args, **kwargs):
        raise OperationalError(
            "SELECT runs.id", {}, Exception("no such column: runs.starting_cash"))

    monkeypatch.setattr(cli, "init_db", lambda **kwargs: None)
    monkeypatch.setattr(cli, "get_session_factory", lambda **kwargs: Session)
    monkeypatch.setattr(cli, "run_comparison", run_comparison)
    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err.startswith(READ)
    assert "no such column: runs.starting_cash" in captured.err
    assert captured.err.count("\n") == 1
    assert "[SQL" not in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    assert closed == [True]


def test_the_password_in_the_url_is_never_printed(real_database_url, capsys):
    real_database_url("postgres://u:secretpw@localhost/db")
    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == OPEN + "Can't load plugin: sqlalchemy.dialects:postgres\n"
    assert "secretpw" not in captured.err
    assert captured.out == ""


def test_an_unknown_run_id_is_still_a_usage_error(monkeypatch, capsys):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    monkeypatch.setattr(cli, "init_db", lambda **kwargs: None)
    monkeypatch.setattr(cli, "get_session_factory", lambda **kwargs: sessionmaker(bind=engine))
    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.splitlines()[-1].endswith("Run 1 not found")
    assert captured.out == ""
