"""run_comparison replays the run's own capital and subtracts the baseline return.

Three lines of run_comparison (app/services/comparison.py) had no test of
their own: the capital base (the run's stored starting_cash, with
settings.starting_cash only as the fallback for a run that has none), the
headline (agent return MINUS baseline return, the number docs/07 calls the
headline), and sharpe_periods_per_year (derived from the poll cadence). Each
could be changed without a failure anywhere in the suite.

Offline: in-memory SQLite, fetch_daily_history and _build_regime_lookup are
replaced so every snapshot sees the same bull regime. With the default
fail-closed settings the agent leg holds, so its return is exactly zero.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import comparison as comparison_module
from app.services.comparison import run_comparison
from app.services.regime import RegimeFeature

PRICES = (100.0, 110.0, 121.0)
BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})


def _settings() -> Settings:
    return Settings(_env_file=None, starting_cash=1000, poll_interval_seconds=60)


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(comparison_module, "fetch_daily_history",
                        lambda *_args, **_kwargs: pd.DataFrame({"Close": [1.0]}))
    monkeypatch.setattr(
        comparison_module, "_build_regime_lookup",
        lambda snapshots, *_args, **_kwargs: {s.created_at.date(): BULL for s in snapshots})
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    # run 1 stored its own capital base; run 2 predates the column and has none
    session.add(Run(id=1, watchlist="X", trade_symbol="X", cash=1000.0, starting_cash=5000.0,
                    status="stopped"))
    session.add(Run(id=2, watchlist="X", trade_symbol="X", cash=1000.0, starting_cash=None,
                    status="stopped"))
    for run_id in (1, 2):
        for day, price in enumerate(PRICES, start=1):
            session.add(Snapshot(run_id=run_id, symbol="X", price=price, volume=1.0,
                                 source="test", created_at=datetime(2024, 1, day, tzinfo=UTC)))
    session.commit()
    yield session
    session.close()


def test_the_replay_uses_the_runs_own_starting_cash_not_the_settings_value(db):
    own_capital = run_comparison(db, 1, _settings())
    settings_fallback = run_comparison(db, 2, _settings())

    assert settings_fallback.baseline.total_costs > 0
    # costs scale with the capital replayed: 5000 stored on the run against
    # the 1000 of settings.starting_cash
    assert own_capital.baseline.total_costs == pytest.approx(
        5 * settings_fallback.baseline.total_costs)
    # returns are relative to the same base, so they do not move
    assert own_capital.baseline.total_return == pytest.approx(
        settings_fallback.baseline.total_return)


def test_the_headline_is_the_agent_return_minus_the_baseline_return(db):
    report = run_comparison(db, 1, _settings())

    assert report.snapshot_count == 3
    assert report.baseline.num_trades > 0
    assert report.baseline.total_return > 0       # bought into a rising price
    assert report.agent.num_trades == 0           # fail-closed: the agent leg holds
    assert report.agent.total_return == 0
    assert report.headline_agent_minus_baseline == pytest.approx(-report.baseline.total_return)
    assert report.headline_agent_minus_baseline < 0


def test_sharpe_periods_per_year_comes_from_the_poll_cadence(db):
    report = run_comparison(db, 1, _settings())

    assert report.sharpe_periods_per_year == 365 * 24 * 60      # one-minute polls
