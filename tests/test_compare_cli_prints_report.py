"""compare-cli prints the comparison report for a run that exists.

Every other compare-cli test stops before the report: an unknown or malformed
run id, the 64-bit bound, --help, and the benchmark-unavailable exit. Nothing
ran the command on a stored run, so it could print nothing and exit 0, or
leave its session open, with the suite green. This runs it on one stored run
and compares stdout with format_report(run_comparison(...)) computed
separately; the report's wording is format_report's own business and is not
pinned here.

Offline: a SQLite file under tmp_path; fetch_daily_history and regime_feature
are replaced so every snapshot sees the same bull regime.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

from app.cli import compare as cli
from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import comparison as comparison_module
from app.services.comparison import format_report, run_comparison
from app.services.regime import RegimeFeature

START = datetime(2024, 1, 1, tzinfo=UTC)
BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})


def _settings() -> Settings:
    return Settings(_env_file=None, poll_interval_seconds=60, fee_pct=0.1, slippage_pct=0.2)


@pytest.fixture
def stored_run(tmp_path, monkeypatch):
    """One stopped run with 40 snapshots in a file-backed database; yields (engine, factory)."""
    monkeypatch.setattr(comparison_module, "fetch_daily_history",
                        lambda *_args, **_kwargs: pd.DataFrame({"Close": [1.0]}))
    monkeypatch.setattr(comparison_module, "regime_feature", lambda *_args, **_kwargs: BULL)
    engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}", poolclass=QueuePool)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as session:
        session.add(Run(id=7, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=2000.0,
                        starting_cash=2000.0, status="stopped"))
        for i in range(40):
            session.add(Snapshot(run_id=7, symbol="BTC-USD", price=100.0 + (i % 7) - 0.05 * i,
                                 volume=1.0, source="test",
                                 created_at=START + timedelta(seconds=60 * i)))
        session.commit()
    monkeypatch.setattr(cli, "init_db", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cli, "get_session_factory", lambda *_args, **_kwargs: factory)
    monkeypatch.setattr(cli, "get_settings", lambda *_args, **_kwargs: _settings())
    yield engine, factory
    engine.dispose()


def test_a_stored_run_prints_its_comparison_report_and_closes_the_session(stored_run, capsys):
    engine, factory = stored_run
    with factory() as session:
        expected = format_report(run_comparison(session, 7, _settings()))
    assert engine.pool.checkedout() == 0

    assert cli.main(["7"]) is None

    captured = capsys.readouterr()
    assert captured.out == expected + "\n"
    assert captured.err == ""
    assert engine.pool.checkedout() == 0
