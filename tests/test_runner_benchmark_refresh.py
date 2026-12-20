"""run_loop downloads the benchmark history again when the UTC day changes
(app/services/runner.py).

The history was fetched once, before the loop, and regime_feature uses only
bars strictly before the poll's day. From the second day on no new bar ever
arrived, so a run left up kept trading on the label of its first day. A
refresh that fails keeps the previous history and is tried again on the next
poll; only a failed FIRST fetch stops the run
(tests/test_runner_benchmark_fetch_failure.py).

Offline: in-memory StaticPool database behind get_session_factory, a patched
_utc_today, recorders for the fetch and for regime_feature, a provider that
sets the day of each poll, and poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import date, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1
DAY_1 = date(2026, 1, 5)
DAY_2 = date(2026, 1, 6)


class _Clock:
    today = DAY_1


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(runner, "_utc_today", lambda: clock.today)
    return clock


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


@pytest.fixture
def histories_used(monkeypatch):
    """The history object regime_feature was handed, one entry per poll."""
    used: list[pd.DataFrame] = []

    def recorder(history, **kwargs):
        used.append(history)
        return RegimeFeature(state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0})

    monkeypatch.setattr(runner, "regime_feature", recorder)
    return used


def _poll_on(days, clock, monkeypatch):
    """One quoted poll per entry of `days`; the loop stops after the last."""
    remaining = list(days)

    class _Provider:
        async def poll(self, watchlist):
            clock.today = remaining.pop(0)
            if not remaining:
                runner._stop_flags[RUN_ID] = True           # this poll still completes
            return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                       timestamp=datetime(2026, 1, 5, 12, 0, 0), source="test")]

    monkeypatch.setattr(runner, "get_provider", lambda name: _Provider())


def _record_fetches(monkeypatch, outcomes):
    """Each fetch takes the next outcome: a frame to return or an error to raise."""
    calls: list[tuple[tuple, dict]] = []
    remaining = list(outcomes)

    def fetch(*args, **kwargs):
        calls.append((args, kwargs))
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(runner, "fetch_daily_history", fetch)
    return calls


async def _run() -> None:
    settings = Settings(_env_file=None, poll_interval_seconds=0, benchmark_symbol="ETH-USD")
    await asyncio.wait_for(runner.run_loop(RUN_ID, settings), 2.0)


async def test_two_polls_on_one_day_fetch_the_benchmark_once(factory, clock, histories_used, monkeypatch):
    first = pd.DataFrame()
    calls = _record_fetches(monkeypatch, [first])
    _poll_on([DAY_1, DAY_1], clock, monkeypatch)

    await _run()

    assert len(calls) == 1
    assert [h is first for h in histories_used] == [True, True]


async def test_a_new_utc_day_fetches_once_more_and_the_new_history_is_used(
        factory, clock, histories_used, monkeypatch):
    first, second = pd.DataFrame(), pd.DataFrame()
    calls = _record_fetches(monkeypatch, [first, second])
    _poll_on([DAY_1, DAY_2, DAY_2], clock, monkeypatch)

    await _run()

    assert calls == [(("ETH-USD",), {"years": 3})] * 2      # same request, one per day
    assert histories_used[0] is first
    assert histories_used[1] is second
    assert histories_used[2] is second


async def test_a_failed_refresh_keeps_the_old_history_and_retries_on_the_next_poll(
        factory, clock, histories_used, monkeypatch, caplog):
    first, second = pd.DataFrame(), pd.DataFrame()
    calls = _record_fetches(monkeypatch, [first, RuntimeError("yfinance down"), second])
    _poll_on([DAY_1, DAY_2, DAY_2], clock, monkeypatch)
    caplog.set_level(logging.WARNING, logger="app.services.runner")

    await _run()

    assert len(calls) == 3
    assert histories_used[1] is first                       # the poll still decided, on the old frame
    assert histories_used[2] is second
    assert [r.levelno for r in caplog.records] == [logging.WARNING]
    assert f"run {RUN_ID}: benchmark refresh failed" in caplog.text
    assert "yfinance down" in caplog.text


async def test_a_stop_requested_during_the_refresh_finalises_the_run(
        factory, clock, histories_used, monkeypatch):
    refreshing = threading.Event()
    calls: list[int] = []

    def fetch(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            refreshing.set()
            time.sleep(0.2)
        return pd.DataFrame()

    monkeypatch.setattr(runner, "fetch_daily_history", fetch)
    _poll_on([DAY_2, DAY_2], clock, monkeypatch)

    task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
    for _ in range(200):
        if refreshing.is_set():
            break
        await asyncio.sleep(0.005)
    assert refreshing.is_set()
    runner.request_stop(RUN_ID)

    await asyncio.wait_for(task, 2.0)
    assert histories_used == []                             # stopped before deciding anything
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
    assert runner._active_tasks == {}
