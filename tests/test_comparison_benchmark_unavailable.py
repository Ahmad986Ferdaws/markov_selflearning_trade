"""A failed benchmark download is reported as such on the comparison surfaces.

run_comparison (app/services/comparison.py) called fetch_daily_history
unguarded. When it raised (ValueError('No data returned for ...') or a
network error) the web route answered a bare 500, and compare-cli's
`except ValueError`, which is meant for an unknown run id, turned it into a
usage error with exit code 2. It is now a BenchmarkUnavailableError: a 503
with a JSON detail on the web, and exit code 1 with the message on stderr in
the CLI. An unknown run id is still a usage error (exit 2).

Offline: fetch_daily_history is replaced by a function that raises, and the
database is in-memory with one run holding one trade-symbol snapshot.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.cli import compare as cli
from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import comparison as comparison_module
from app.services.comparison import BenchmarkUnavailableError, run_comparison

MESSAGE = "benchmark history for BTC-USD is unavailable: No data returned for BTC-USD"


@pytest.fixture
def session_factory(monkeypatch):
    def _no_data(symbol, **_kwargs):
        raise ValueError(f"No data returned for {symbol}")

    monkeypatch.setattr(comparison_module, "fetch_daily_history", _no_data)
    # TestClient serves requests on a worker thread; share one in-memory DB
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add(Run(id=1, strategy="baseline", watchlist="BTC-USD", trade_symbol="BTC-USD",
                   cash=1000.0, starting_cash=1000.0, status="stopped"))
        db.add(Snapshot(run_id=1, symbol="BTC-USD", price=50_000.0, volume=1.0, source="test"))
        db.commit()
    return factory


def test_run_comparison_raises_benchmark_unavailable_and_keeps_the_cause(session_factory):
    with session_factory() as db, pytest.raises(BenchmarkUnavailableError) as exc:
        run_comparison(db, 1, Settings(_env_file=None))

    assert str(exc.value) == MESSAGE
    assert isinstance(exc.value, RuntimeError) and not isinstance(exc.value, ValueError)
    assert isinstance(exc.value.__cause__, ValueError)


def test_the_comparison_endpoint_answers_503_with_a_json_detail(session_factory):
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    db = session_factory()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    try:
        resp = TestClient(app).get("/runs/1/comparison")
    finally:
        app.dependency_overrides.clear()
        db.close()

    assert resp.status_code == 503                          # was an unhandled 500
    assert resp.json() == {"detail": MESSAGE}


def test_compare_cli_exits_1_with_the_message_on_stderr(session_factory, monkeypatch, capsys):
    monkeypatch.setattr(cli, "init_db", lambda: None)
    monkeypatch.setattr(cli, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    with pytest.raises(SystemExit) as exc:
        cli.main(["1"])

    assert exc.value.code == 1                              # was 2: reported as a usage error
    captured = capsys.readouterr()
    assert captured.err.strip() == MESSAGE
    assert "usage:" not in captured.err
    assert captured.out == ""                               # no report was printed


def test_an_unknown_run_id_is_still_a_usage_error(session_factory, monkeypatch, capsys):
    monkeypatch.setattr(cli, "init_db", lambda: None)
    monkeypatch.setattr(cli, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    with pytest.raises(SystemExit) as exc:
        cli.main(["999"])

    assert exc.value.code == 2
    assert "Run 999 not found" in capsys.readouterr().err
