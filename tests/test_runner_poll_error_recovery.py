"""An exception in one legacy runner poll is logged and the next poll still runs.

run_loop (app/services/runner.py) wraps each poll in `except Exception:
logger.exception("run_loop error run_id=%s", run_id)`, then sleeps and loops:
a transient provider failure must cost one poll, not the run. That contract
was untested. Here the provider raises RuntimeError('transient') on its first
poll; the error is logged once with its traceback, the second poll books a
trade, the task stays alive until request_stop, and the row ends 'stopped'.

Offline: in-memory StaticPool database, empty benchmark history, a bull regime
stub (so baseline BUYs), a fake provider that parks inside its third poll, and
poll_interval_seconds=0.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from datetime import UTC, datetime

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Trade
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1


@pytest.fixture
def factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine)
    with session_factory() as db:
        db.add(Run(id=RUN_ID, status="running", strategy="baseline",
                   watchlist="BTC-USD", trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: session_factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "regime_feature", lambda *args, **kwargs: RegimeFeature(
        state="bull", p_next={"bull": 0.6, "bear": 0.2, "sideways": 0.2}))
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    return session_factory


class _FlakyProvider:
    """Poll 1 raises, poll 2 returns a BTC-USD quote, poll 3 parks until cancelled."""

    def __init__(self) -> None:
        self.polls = 0
        self.third_poll = asyncio.Event()
        self._never = asyncio.Event()

    async def poll(self, watchlist):
        self.polls += 1
        if self.polls == 1:
            raise RuntimeError("transient")
        if self.polls >= 3:
            self.third_poll.set()
            await self._never.wait()
        return [NormalizedSnapshot(symbol="BTC-USD", price=100.0,
                                   timestamp=datetime(2026, 1, 1, tzinfo=UTC))]


async def test_a_poll_that_raises_is_logged_and_the_next_poll_still_trades(factory, monkeypatch, caplog):
    provider = _FlakyProvider()
    monkeypatch.setattr(runner, "get_provider", lambda name: provider)

    with caplog.at_level(logging.ERROR, logger="app.services.runner"):
        task = runner.start_run_task(RUN_ID, Settings(_env_file=None, poll_interval_seconds=0))
        try:
            await asyncio.wait_for(provider.third_poll.wait(), 2.0)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            pytest.fail("the loop did not keep polling after the failed poll")

        assert not task.done()                          # the error did not end the run
        with factory() as db:
            first = db.query(Trade).order_by(Trade.id).first()
            assert db.get(Run, RUN_ID).status == "running"
        assert first is not None, "the poll after the failure booked no trade"
        assert (first.symbol, first.enforced_action) == ("BTC-USD", "BUY")

        runner.request_stop(RUN_ID)
        await asyncio.wait_for(task, 2.0)

    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r.getMessage() for r in errors] == [f"run_loop error run_id={RUN_ID}"]
    assert errors[0].exc_info is not None
    assert isinstance(errors[0].exc_info[1], RuntimeError)
    assert str(errors[0].exc_info[1]) == "transient"
    with factory() as db:
        assert db.get(Run, RUN_ID).status == "stopped"
    assert RUN_ID not in runner._active_tasks
    assert RUN_ID not in runner._stop_flags
