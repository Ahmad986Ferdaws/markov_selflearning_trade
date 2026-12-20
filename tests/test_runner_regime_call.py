"""What the live runner hands fetch_daily_history and regime_feature
(app/services/runner.py).

Three arguments were unpinned: a mutation run changed each and no test failed.
`as_of` is what keeps the current day's unfinished bar out of the live decision
(regime_feature drops the bars from as_of's day on); the fetch must ask for
BENCHMARK_SYMBOL, which only differs from REGIME_SYMBOL when one is overridden;
and the absolute-mode thresholds must come from Settings. Every value below is
set away from its default so a swapped or hardcoded argument shows.

Offline: in-memory StaticPool database behind get_session_factory, one quoted
poll, recorders in place of the fetch and of regime_feature, and
poll_interval_seconds=30 so the loop is asleep after its first pass.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone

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
QUOTE_TIME = datetime(2026, 1, 5, 12, 0, 0, tzinfo=timezone.utc)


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
    # one benchmark fetch whatever the wall clock does, should the loop ever
    # refetch when the UTC day changes
    monkeypatch.setattr(runner, "_utc_today", lambda: date(2026, 1, 5), raising=False)
    return session_factory


class _OneQuoteProvider:
    async def poll(self, watchlist):
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0, volume=1.0,
                                   timestamp=QUOTE_TIME, source="test")]


async def test_the_runner_passes_the_benchmark_frame_the_settings_and_the_quote_time(factory, monkeypatch):
    sentinel = pd.DataFrame()
    fetches: list[tuple[tuple, dict]] = []
    regime_calls: list[tuple[tuple, dict]] = []
    decided = asyncio.Event()

    def fetch(*args, **kwargs):
        fetches.append((args, kwargs))
        return sentinel

    def regime(*args, **kwargs):
        regime_calls.append((args, kwargs))
        decided.set()
        return RegimeFeature(state="sideways", p_next={"bull": 0.0, "sideways": 1.0, "bear": 0.0})

    monkeypatch.setattr(runner, "fetch_daily_history", fetch)
    monkeypatch.setattr(runner, "regime_feature", regime)
    monkeypatch.setattr(runner, "get_provider", lambda name: _OneQuoteProvider())
    settings = Settings(_env_file=None, benchmark_symbol="ETH-USD", regime_symbol="SPY",
                        regime_window=7, regime_k=0.3, regime_mode="absolute",
                        regime_bull_thresh=0.01, regime_bear_thresh=-0.03,
                        poll_interval_seconds=30)

    task = runner.start_run_task(RUN_ID, settings)
    await asyncio.wait_for(decided.wait(), 2.0)
    await asyncio.sleep(0.05)                               # let the pass book its decision and sleep
    runner.request_stop(RUN_ID)
    await asyncio.wait_for(task, 2.0)

    assert fetches == [(("ETH-USD",), {"years": 3})]        # BENCHMARK_SYMBOL, not REGIME_SYMBOL
    assert len(regime_calls) == 1
    args, kwargs = regime_calls[0]
    assert len(args) == 1 and args[0] is sentinel           # the frame that was fetched
    assert kwargs == {
        "window": 7,
        "k": 0.3,
        "mode": "absolute",
        "bull_thresh": 0.01,
        "bear_thresh": -0.03,
        "as_of": QUOTE_TIME,
    }
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
