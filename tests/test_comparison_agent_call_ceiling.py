"""The opt-in legacy replay stops making live agent calls at AGENT_MAX_CALLS.

With ALLOW_LEGACY_AGENT_API=true, GET /runs/{id}/comparison made one live
agent call per snapshot of the run with no ceiling and no cache (a run polled
every 15 s for a day has 5,760 snapshots). The replay now counts its calls,
holds once Settings.agent_max_calls is reached, and says so in a warning.

Offline: fetch_daily_history returns a synthetic frame and
agent_service.get_agent_decision_sync is a counting fake.
"""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.schemas.agent import AgentDecision
from app.schemas.runs import StrategyMetricsResponse
from app.services import comparison as comparison_module
from app.services.comparison import format_report, run_comparison

PRICES = [100.0, 101.0, 102.0, 100.0, 103.0]


def _fake_history(*_args, **_kwargs) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    closes = 100 * np.cumprod(1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 120), index=idx))
    return pd.DataFrame({"Close": closes})


@pytest.fixture
def replay(monkeypatch):
    """A stopped run with five snapshots, and the list of live agent calls made."""
    monkeypatch.setattr(comparison_module, "fetch_daily_history", _fake_history)
    calls: list[str] = []

    def counting_agent(metrics, feature, symbol, settings):
        calls.append(symbol)
        return AgentDecision(action="HOLD", percentage=0, reasoning="test")

    monkeypatch.setattr(comparison_module.agent_service, "get_agent_decision_sync", counting_agent)
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    db.add(Run(id=1, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000, status="stopped"))
    for i, price in enumerate(PRICES):
        db.add(Snapshot(run_id=1, symbol="BTC-USD", price=price, source="test",
                        created_at=datetime(2024, 1, 1 + i, tzinfo=UTC)))
    db.commit()
    yield db, calls
    db.close()


def _opted_in(**overrides) -> Settings:
    return Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key="x", **overrides)


def _budget_warnings(report) -> list[str]:
    return [w for w in report.warnings if "Agent call budget" in w]


def test_the_replay_stops_calling_the_agent_at_the_ceiling_and_says_so(replay):
    db, calls = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=2))
    assert len(calls) == 2
    assert _budget_warnings(report) == [
        "Agent call budget (2) exhausted after 2 snapshots; "
        "the remaining 3 agent decisions were HOLD."
    ]
    assert "Agent call budget (2) exhausted" in format_report(report)
    assert report.snapshot_count == len(PRICES)


def test_a_ceiling_above_the_snapshot_count_changes_nothing(replay):
    db, calls = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=64))
    assert len(calls) == len(PRICES)
    assert _budget_warnings(report) == []


def test_a_ceiling_equal_to_the_snapshot_count_is_not_reported_as_exhausted(replay):
    db, calls = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=len(PRICES)))
    assert len(calls) == len(PRICES)
    assert _budget_warnings(report) == []


@pytest.mark.parametrize("ceiling", [0, -3])
def test_a_zero_or_negative_ceiling_makes_no_call_at_all(replay, ceiling):
    db, calls = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=ceiling))
    assert calls == []
    assert _budget_warnings(report) == [
        f"Agent call budget ({ceiling}) exhausted after 0 snapshots; "
        "the remaining 5 agent decisions were HOLD."
    ]


def test_the_default_fail_closed_path_still_makes_no_call_and_no_budget_warning(replay):
    db, calls = replay
    report = run_comparison(db, 1, Settings(_env_file=None, anthropic_api_key="x", agent_max_calls=2))
    assert calls == []
    assert _budget_warnings(report) == []


def test_the_counter_stays_out_of_the_metrics_the_http_response_is_built_from(replay):
    db, _ = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=2))
    # runs.py builds StrategyMetricsResponse(**dataclasses.asdict(report.agent))
    assert set(dataclasses.asdict(report.agent)) == set(StrategyMetricsResponse.model_fields)
    StrategyMetricsResponse(**dataclasses.asdict(report.agent))
