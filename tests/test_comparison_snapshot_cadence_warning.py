"""run_comparison warns when the recorded snapshot spacing is not the poll setting.

The legacy replay (app/services/comparison.py) annualises its Sharpe with
SECONDS_PER_YEAR / settings.poll_interval_seconds: the CURRENT setting, not
the cadence the run was recorded at (the Run row stores no interval). One
stored run replayed under POLL_INTERVAL_SECONDS=15, 60 and 3600 therefore
gives three different Sharpe figures, and nothing said so. The report now
carries a warning when the median gap between the trade symbol's snapshots is
more than a factor of two away from the setting. It is a warning only: no
metric moves.

Offline: in-memory SQLite; fetch_daily_history and regime_feature are replaced
so every snapshot sees the same bull regime without any price history.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run, Snapshot
from app.services import comparison as comparison_module
from app.services.comparison import _simulate_strategy, run_comparison
from app.services.regime import RegimeFeature

START = datetime(2024, 1, 1, tzinfo=UTC)
BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})
SPACED_60S, TWO_SNAPSHOTS, ONE_SECOND = 1, 2, 3


def _settings(poll_interval_seconds: int) -> Settings:
    return Settings(_env_file=None, starting_cash=1000,
                    poll_interval_seconds=poll_interval_seconds)


def _cadence_warnings(report) -> list[str]:
    return [w for w in report.warnings if "POLL_INTERVAL_SECONDS" in w]


@pytest.fixture
def db(monkeypatch):
    monkeypatch.setattr(comparison_module, "fetch_daily_history",
                        lambda *_args, **_kwargs: pd.DataFrame({"Close": [1.0]}))
    monkeypatch.setattr(comparison_module, "regime_feature", lambda *_args, **_kwargs: BULL)
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    for run_id in (SPACED_60S, TWO_SNAPSHOTS, ONE_SECOND):
        session.add(Run(id=run_id, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0,
                        starting_cash=1000.0, status="stopped"))
    for i in range(200):
        price = 100.0 + (i % 7) - 0.05 * i
        session.add(Snapshot(run_id=SPACED_60S, symbol="BTC-USD", price=price, volume=1.0,
                             source="test", created_at=START + timedelta(seconds=60 * i)))
        # stored within one second, as a burst of fixture rows is
        session.add(Snapshot(run_id=ONE_SECOND, symbol="BTC-USD", price=price, volume=1.0,
                             source="test", created_at=START))
    for i in range(2):
        session.add(Snapshot(run_id=TWO_SNAPSHOTS, symbol="BTC-USD", price=100.0 + i, volume=1.0,
                             source="test", created_at=START + timedelta(seconds=60 * i)))
    session.commit()
    yield session
    session.close()


@pytest.mark.parametrize(("interval", "per_year"), [(15, "2,102,400"), (3600, "8,760")])
def test_a_setting_far_from_the_recorded_spacing_is_warned_about_once(db, interval, per_year):
    report = run_comparison(db, SPACED_60S, _settings(interval))

    assert report.snapshot_count == 200
    assert _cadence_warnings(report) == [
        f"Snapshots are a median 60 s apart but POLL_INTERVAL_SECONDS is {interval}: "
        f"the Sharpe is annualised at the configured cadence ({per_year}/yr), "
        "not the recorded one."
    ]


@pytest.mark.parametrize("interval", [60, 30, 120])
def test_a_setting_within_a_factor_of_two_of_the_recorded_spacing_is_not_warned_about(
        db, interval):
    report = run_comparison(db, SPACED_60S, _settings(interval))

    assert report.snapshot_count == 200
    assert _cadence_warnings(report) == []


def test_two_snapshots_are_too_few_to_call_a_cadence(db):
    report = run_comparison(db, TWO_SNAPSHOTS, _settings(3600))

    assert report.snapshot_count == 2
    assert _cadence_warnings(report) == []


def test_snapshots_stored_within_one_second_are_not_warned_about(db):
    report = run_comparison(db, ONE_SECOND, _settings(15))

    assert report.snapshot_count == 200
    assert _cadence_warnings(report) == []


@pytest.mark.parametrize("interval", [15, 60, 3600])
def test_the_metrics_are_those_of_a_replay_without_the_check(db, interval):
    settings = _settings(interval)
    snapshots = (db.query(Snapshot).filter(Snapshot.run_id == SPACED_60S)
                 .order_by(Snapshot.created_at, Snapshot.id).all())
    lookup = {snap.created_at.date(): BULL for snap in snapshots}

    report = run_comparison(db, SPACED_60S, settings)

    assert report.baseline.num_trades > 0
    assert asdict(report.baseline) == asdict(
        _simulate_strategy("baseline", snapshots, settings, False, lookup, starting_cash=1000.0))
    assert asdict(report.agent) == asdict(
        _simulate_strategy("agent", snapshots, settings, True, lookup, starting_cash=1000.0))
    assert report.headline_agent_minus_baseline == (
        report.agent.total_return - report.baseline.total_return)
    assert report.sharpe_periods_per_year == 365 * 24 * 60 * 60 / interval


def _three_snapshot_run(db, run_id: int, second_gap: int) -> None:
    db.add(Run(id=run_id, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0,
               starting_cash=1000.0, status="stopped"))
    for i, offset in enumerate((0, 15, 15 + second_gap)):
        db.add(Snapshot(run_id=run_id, symbol="BTC-USD", price=100.0 + i, volume=1.0,
                        source="test", created_at=START + timedelta(seconds=offset)))
    db.commit()


def test_two_gaps_use_the_mean_of_both_as_the_median(db):
    # gaps 15 s and 60 s: the median is 37.5 s, under half of 90 s. Taking the
    # upper middle value (60 s) would have stayed inside the tolerance.
    _three_snapshot_run(db, 10, second_gap=60)

    warnings = _cadence_warnings(run_comparison(db, 10, _settings(90)))

    assert len(warnings) == 1
    assert warnings[0].startswith("Snapshots are a median 38 s apart")


def test_two_gaps_whose_mean_is_inside_the_tolerance_are_not_warned_about(db):
    # gaps 15 s and 90 s: the median is 52.5 s, inside [15, 60] for a 30 s
    # setting. The upper middle value (90 s) would have warned.
    _three_snapshot_run(db, 11, second_gap=90)

    assert _cadence_warnings(run_comparison(db, 11, _settings(30))) == []
