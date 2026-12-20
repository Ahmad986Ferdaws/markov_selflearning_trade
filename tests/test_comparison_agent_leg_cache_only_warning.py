"""The comparison report says so when AGENT_CACHE_ONLY held its agent leg.

With agent_cache_only=True the legacy agent returns HOLD for every snapshot
(app/services/agent.py), because it has no response cache to serve from. The
report's "Agent leg did not run" caveat covered only the disabled API and the
missing key, so an opted-in replay with a key printed a flat agent column with
no word that the agent never ran.

Offline: fetch_daily_history is replaced by a synthetic history and the
database is in-memory; cache-only mode returns before any client is built.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import comparison as comparison_module
from app.services.comparison import _validate_report, format_report, run_comparison

CACHE_ONLY = (
    "Agent leg did not run: AGENT_CACHE_ONLY is set and the legacy agent has no response cache, "
    "so the agent column is a constant HOLD and the headline is minus the baseline return, "
    "not a comparison."
)
NO_KEY = (
    "Agent leg did not run: no ANTHROPIC_API_KEY is set, so the agent "
    "column is a constant HOLD and the headline is minus the baseline return, not a comparison."
)


def _fake_history(*_args, **_kwargs) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    closes = 100 * np.cumprod(1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 120), index=idx))
    return pd.DataFrame({"Close": closes})


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(comparison_module, "fetch_daily_history", _fake_history)
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    session.add(Run(id=1, strategy="baseline", watchlist="BTC-USD", trade_symbol="BTC-USD",
                    cash=1000.0, starting_cash=1000.0, status="stopped"))
    for day, price in ((1, 100.0), (2, 101.0)):
        session.add(Snapshot(run_id=1, symbol="BTC-USD", price=price, volume=1.0, source="test",
                             created_at=datetime(2024, 1, day, tzinfo=UTC)))
    session.commit()
    yield session
    session.close()


def _agent_leg_warnings(warnings: list[str]) -> list[str]:
    return [w for w in warnings if "Agent leg did not run" in w]


def test_an_opted_in_cache_only_replay_warns_that_the_agent_leg_did_not_run(db):
    report = run_comparison(db, 1, Settings(
        _env_file=None, allow_legacy_agent_api=True, anthropic_api_key="offline-placeholder",
        agent_cache_only=True))

    assert _agent_leg_warnings(report.warnings) == [CACHE_ONLY]
    assert report.warnings[:-1] == _validate_report(report)     # appended; nothing was dropped
    assert report.agent.num_trades == 0
    assert f"  - {CACHE_ONLY}" in format_report(report).splitlines()


def test_without_a_key_the_key_less_wording_still_wins_over_cache_only(db):
    report = run_comparison(db, 1, Settings(
        _env_file=None, allow_legacy_agent_api=True, anthropic_api_key="",
        agent_cache_only=True))

    assert _agent_leg_warnings(report.warnings) == [NO_KEY]
    assert report.agent.num_trades == 0
