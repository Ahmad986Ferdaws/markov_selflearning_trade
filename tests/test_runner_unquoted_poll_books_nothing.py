"""A poll with no quote for the trade symbol stores what it got, sleeps one
poll interval and decides nothing (app/services/runner.py).

`run_loop` skips the rest of the pass when the trade symbol has no price:
`db.close(); await asyncio.sleep(...); continue`. Without the `continue` the
loop would fall through to the regime feature and to apply_trade with a price
of None, and would sleep a second time in the same pass. The unquoted case in
tests/test_runner_releases_connection.py only counts checked-out connections,
so nothing said the pass ends there.

Offline: a file-backed SQLite database in tmp_path, an empty benchmark fetch,
a fake provider and a fake sleep that stops the run on its second call.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timezone

import pandas as pd
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot, Trade
from app.schemas.snapshot import NormalizedSnapshot
from app.services import runner
from app.services.regime import RegimeFeature

RUN_ID = 1


@pytest.fixture
def session_factory(tmp_path, monkeypatch):
    engine = create_engine(f"sqlite:///{tmp_path / 'runs.db'}",
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as db:
        db.add(Run(id=RUN_ID, status="running", watchlist="BTC-USD,ETH-USD",
                   trade_symbol="BTC-USD"))
        db.commit()
    monkeypatch.setattr(runner, "get_session_factory", lambda: factory)
    monkeypatch.setattr(runner, "fetch_daily_history", lambda *args, **kwargs: pd.DataFrame())
    monkeypatch.setattr(runner, "_active_tasks", {})
    monkeypatch.setattr(runner, "_stop_flags", {})
    yield factory
    engine.dispose()


class _EthOnlyProvider:
    """Every poll quotes ETH-USD only: the trade symbol, BTC-USD, has no price."""

    async def poll(self, watchlist):
        return [NormalizedSnapshot(symbol="ETH-USD", price=50.0, volume=1.0,
                                   timestamp=datetime(2024, 6, 3, 12, 0, tzinfo=timezone.utc))]


async def test_an_unquoted_poll_sleeps_once_and_makes_no_decision(
        session_factory, monkeypatch, caplog):
    regime_calls: list[tuple] = []

    def record_regime_feature(*args, **kwargs):
        regime_calls.append((args, kwargs))
        return RegimeFeature(state="bull", p_next={"bull": 1.0, "bear": 0.0, "sideways": 0.0})

    sleeps: list[float] = []

    async def record_sleep(seconds, **kwargs):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            runner._stop_flags[RUN_ID] = True

    monkeypatch.setattr(runner, "get_provider", lambda name, **kwargs: _EthOnlyProvider())
    monkeypatch.setattr(runner, "regime_feature", record_regime_feature)
    monkeypatch.setattr(runner, "_utc_today", lambda: date(2024, 6, 3))
    monkeypatch.setattr(runner.asyncio, "sleep", record_sleep)

    settings = Settings(_env_file=None, poll_interval_seconds=7)
    with caplog.at_level(logging.ERROR, logger="app.services.runner"):
        await asyncio.wait_for(runner.run_loop(RUN_ID, settings), 2.0)

    with session_factory() as db:
        snapshots = db.execute(select(Snapshot)).scalars().all()
        assert [s.symbol for s in snapshots] == ["ETH-USD", "ETH-USD"]   # both polls stored
        assert db.execute(select(func.count()).select_from(Trade)).scalar() == 0
        assert db.get(Run, RUN_ID).status == "stopped"
    assert sleeps == [7, 7]                      # one sleep per poll, not two
    assert regime_calls == []                    # no decision was started
    assert caplog.records == []                  # and nothing went wrong on the way
