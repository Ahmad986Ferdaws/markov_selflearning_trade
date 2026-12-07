"""The comparison report says so when its agent leg never ran.

With the default allow_legacy_agent_api=False, _simulate_strategy
(app/services/comparison.py) replaces every agent decision with HOLD, and
with an empty ANTHROPIC_API_KEY the legacy agent returns HOLD as well. The
report still printed an "Agent" column and a "Headline (agent - baseline
return)" with no caveat. run_comparison now appends one warning in either
case; no metric changes, and the validation warnings before it are kept.

Offline: fetch_daily_history is replaced by a synthetic history, the database
is in-memory, and the one test whose agent leg does run uses a fake decision.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.schemas.agent import AgentDecision
from app.services import comparison as comparison_module
from app.services.comparison import _validate_report, format_report, run_comparison

DISABLED = (
    "Agent leg did not run: the legacy agent API is disabled (fail-closed), so the agent "
    "column is a constant HOLD and the headline is minus the baseline return, not a comparison."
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
    # TestClient serves requests on a worker thread; share one in-memory DB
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


def test_default_settings_append_one_warning_that_the_agent_leg_is_disabled(db):
    report = run_comparison(db, 1, Settings(_env_file=None))

    assert _agent_leg_warnings(report.warnings) == [DISABLED]
    assert report.warnings[-1] == DISABLED
    assert report.warnings[:-1] == _validate_report(report)     # appended; nothing was dropped
    assert report.agent.num_trades == 0
    assert report.headline_agent_minus_baseline == -report.baseline.total_return
    assert f"  - {DISABLED}" in format_report(report).splitlines()


def test_the_warning_reaches_the_comparison_endpoint(db):
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)
    try:
        resp = TestClient(app).get("/runs/1/comparison")
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert _agent_leg_warnings(body["warnings"]) == [DISABLED]
    assert DISABLED in body["report_text"]


def test_an_opted_in_replay_without_an_api_key_gets_the_key_less_wording(db):
    report = run_comparison(
        db, 1, Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key=""))

    assert _agent_leg_warnings(report.warnings) == [NO_KEY]
    assert report.warnings[:-1] == _validate_report(report)
    assert report.agent.num_trades == 0


def test_no_agent_leg_warning_when_the_agent_leg_does_run(db, monkeypatch):
    calls: list[str] = []

    def fake_agent_decision(_metrics, _feature, symbol, _settings, *_request_budget):
        calls.append(symbol)
        return AgentDecision(action="HOLD", percentage=0, reasoning="test")

    monkeypatch.setattr(comparison_module.agent_service, "get_agent_decision_sync",
                        fake_agent_decision)

    report = run_comparison(
        db, 1, Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key="test"))

    assert calls == ["BTC-USD", "BTC-USD"]
    assert _agent_leg_warnings(report.warnings) == []
    assert report.warnings == _validate_report(report)


def test_the_two_empty_report_paths_still_carry_exactly_one_warning(db):
    db.add(Run(id=2, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0, status="stopped"))
    db.add(Run(id=3, watchlist="ETH-USD,BTC-USD", trade_symbol="BTC-USD", cash=1000.0,
               status="stopped"))
    db.add(Snapshot(run_id=3, symbol="ETH-USD", price=2000.0, volume=1.0, source="test"))
    db.commit()
    settings = Settings(_env_file=None)

    assert run_comparison(db, 2, settings).warnings == ["No snapshots for run; nothing to compare."]
    [warning] = run_comparison(db, 3, settings).warnings
    assert warning.startswith("No snapshots for trade symbol 'BTC-USD'")
