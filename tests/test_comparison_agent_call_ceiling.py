"""The opt-in legacy replay stops making live agent calls at AGENT_MAX_CALLS.

With ALLOW_LEGACY_AGENT_API=true, GET /runs/{id}/comparison made one live
agent call per snapshot of the run with no ceiling and no cache (a run polled
every 15 s for a day has 5,760 snapshots). The replay now counts its provider
requests, holds once Settings.agent_max_calls is reached, and says so in a
warning. A JSON-repair request is a provider request too, so it is charged and
refused like any other.

Offline: fetch_daily_history returns a synthetic frame, and the REAL
agent_service.get_agent_decision_sync runs against a fake `anthropic` module
whose `messages.create(**kwargs)` is recorded, so `calls` below is the list of
requests that would have been billed.
"""

from __future__ import annotations

import dataclasses
import sys
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.schemas.agent import AgentDecision
from app.schemas.runs import StrategyMetricsResponse
from app.services import agent as agent_service
from app.services import comparison as comparison_module
from app.services.comparison import format_report, run_comparison
from app.services.regime import RegimeFeature

PRICES = [100.0, 101.0, 102.0, 100.0, 103.0]
VALID_REPLY = '{"action":"HOLD","percentage":0,"reasoning":"test"}'
REPAIRED_BUY = '{"action":"BUY","percentage":50,"reasoning":"repaired"}'


def _fake_history(*_args, **_kwargs) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    closes = 100 * np.cumprod(1 + pd.Series(np.random.default_rng(0).normal(0, 0.01, 120), index=idx))
    return pd.DataFrame({"Close": closes})


@pytest.fixture
def scripted_replies() -> list[str]:
    """Replies the fake client serves first, in order; after them VALID_REPLY."""
    return []


@pytest.fixture
def provider_requests(monkeypatch, scripted_replies) -> list[dict]:
    """Install a fake `anthropic`; returns the log of every messages.create(**kwargs)."""
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        text = scripted_replies.pop(0) if scripted_replies else VALID_REPLY
        return SimpleNamespace(content=[SimpleNamespace(text=text)])

    class FakeAnthropic:
        def __init__(self, api_key, max_retries=None):
            self.messages = SimpleNamespace(create=create)

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeAnthropic))
    return calls


@pytest.fixture
def replay(monkeypatch, provider_requests):
    """A stopped run with five snapshots, and the list of provider requests made."""
    monkeypatch.setattr(comparison_module, "fetch_daily_history", _fake_history)
    calls = provider_requests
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
        "Agent call budget (2) exhausted after 2 live requests; "
        "3 agent decisions were HOLD."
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


def test_a_zero_ceiling_makes_no_call_at_all(replay):
    db, calls = replay
    report = run_comparison(db, 1, _opted_in(agent_max_calls=0))
    assert calls == []
    assert _budget_warnings(report) == [
        "Agent call budget (0) exhausted after 0 live requests; "
        "5 agent decisions were HOLD."
    ]


def test_a_negative_ceiling_is_refused_before_any_replay():
    # A negative AGENT_MAX_CALLS used to load and behave like 0; it is now
    # refused when the settings load (tests/test_settings_agent_max_calls_bounds.py).
    with pytest.raises(ValidationError, match="agent_max_calls"):
        _opted_in(agent_max_calls=-3)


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


# --- a JSON-repair request is a provider request: charged and refused alike ---

def test_a_malformed_first_reply_cannot_buy_a_second_request_under_a_ceiling_of_one(
        replay, scripted_replies):
    db, calls = replay
    scripted_replies.extend(["not json", REPAIRED_BUY])
    report = run_comparison(db, 1, _opted_in(agent_max_calls=1))
    assert len(calls) == 1                       # the repair request was never sent
    assert scripted_replies == [REPAIRED_BUY]    # ... so its reply was never served
    assert report.agent.num_trades == 0          # the unrepaired decision is a HOLD
    assert _budget_warnings(report) == [
        "Agent call budget (1) exhausted after 1 live requests; "
        "5 agent decisions were HOLD."
    ]


def test_a_ceiling_of_two_pays_for_the_first_request_and_its_repair_and_nothing_more(
        replay, scripted_replies):
    db, calls = replay
    scripted_replies.extend(["not json", REPAIRED_BUY])
    report = run_comparison(db, 1, _opted_in(agent_max_calls=2))
    assert len(calls) == 2
    assert [len(c["messages"]) for c in calls] == [1, 3]   # the second one IS the repair turn
    assert calls[1]["messages"][1] == {"role": "assistant", "content": "not json"}
    assert scripted_replies == []
    assert _budget_warnings(report) == [
        "Agent call budget (2) exhausted after 2 live requests; "
        "4 agent decisions were HOLD."
    ]


def test_replies_that_are_always_malformed_cannot_spend_twice_the_ceiling(
        replay, scripted_replies):
    db, calls = replay
    scripted_replies.extend(["not json"] * 20)   # every request and every repair is malformed
    report = run_comparison(db, 1, _opted_in(agent_max_calls=4))
    assert len(calls) == 4                       # was 8: four snapshots, each with a repair
    assert _budget_warnings(report) == [
        "Agent call budget (4) exhausted after 4 live requests; "
        "3 agent decisions were HOLD."
    ]


def test_a_repair_inside_a_roomy_ceiling_is_made_and_is_not_reported(replay, scripted_replies):
    db, calls = replay
    scripted_replies.append("not json")
    report = run_comparison(db, 1, _opted_in(agent_max_calls=64))
    assert len(calls) == len(PRICES) + 1         # five decisions plus the one repair
    assert _budget_warnings(report) == []


def test_an_opted_in_replay_without_a_key_makes_no_request_and_spends_no_budget(replay):
    db, calls = replay
    report = run_comparison(
        db, 1, Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key="",
                        agent_max_calls=2))
    assert calls == []
    assert _budget_warnings(report) == []


def test_the_helper_called_without_a_budget_still_repairs_exactly_as_before(
        provider_requests, scripted_replies):
    scripted_replies.extend(["not json", REPAIRED_BUY])
    feature = RegimeFeature(state="bull", p_next={"bull": 0.5, "bear": 0.2, "sideways": 0.3})
    decision = agent_service.get_agent_decision_sync(
        {"price": 100.0}, feature, "BTC-USD", _opted_in(agent_max_calls=0))
    assert decision == AgentDecision(action="BUY", percentage=50, reasoning="repaired")
    assert len(provider_requests) == 2
