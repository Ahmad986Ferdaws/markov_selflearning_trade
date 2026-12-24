"""compare-cli refuses a run id outside the signed 64-bit range (app/cli/compare.py).

SQLite's INTEGER primary key is a signed 64-bit value. An id past it reached
`db.get(Run, run_id)` and the driver raised OverflowError, which main() does
not catch, so the CLI printed a traceback. The web route has refused such an
id since its RunId bound; the CLI now reports a usage error (exit 2) before it
loads settings or opens the database. The two edge ids still reach the lookup.

init_db is replaced by a recorder and the session factory by one bound to an
in-memory SQLite database with the tables created, so nothing touches
paper_trading.db.
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.cli import compare as cli
from app.models.base import Base


@pytest.fixture
def init_db_calls(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    calls: list[int] = []
    monkeypatch.setattr(cli, "init_db", lambda **kwargs: calls.append(1))
    monkeypatch.setattr(cli, "get_session_factory", lambda: sessionmaker(bind=engine))
    return calls


@pytest.mark.parametrize("run_id", ["9223372036854775808", "-9223372036854775809"])
def test_a_run_id_outside_the_64_bit_range_is_a_usage_error_before_the_database(
        init_db_calls, capsys, run_id):
    with pytest.raises(SystemExit) as exc:
        cli.main([run_id])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("usage: compare-cli")
    assert f"run_id {run_id} is outside the signed 64-bit range" in captured.err
    assert captured.out == ""
    assert init_db_calls == []


@pytest.mark.parametrize("run_id", ["9223372036854775807", "-9223372036854775808"])
def test_the_two_edge_ids_still_reach_the_lookup(init_db_calls, capsys, run_id):
    with pytest.raises(SystemExit) as exc:
        cli.main([run_id])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert f"Run {run_id} not found" in captured.err
    assert captured.out == ""
    assert init_db_calls == [1]
