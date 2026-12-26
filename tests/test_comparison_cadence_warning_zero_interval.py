"""The cadence warning names the POLL_INTERVAL_SECONDS that is configured.

run_comparison compares the recorded snapshot spacing with the setting clamped
to at least one second, and its warning printed that clamped value as if it
were the setting: with POLL_INTERVAL_SECONDS=0 it read "is 1". The text now
states the setting and what it was treated as. For a setting of 1 or more the
text is unchanged (tests/test_comparison_snapshot_cadence_warning.py pins it).

Offline: in-memory SQLite; fetch_daily_history and regime_feature are replaced
so every snapshot sees the same bull regime without any price history.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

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

START = datetime(2024, 1, 1, tzinfo=UTC)
BULL = RegimeFeature(state="bull", p_next={"bull": 0.9, "bear": 0.05, "sideways": 0.05})
SPACED_60S, SPACED_1S = 1, 2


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
    for run_id, spacing in ((SPACED_60S, 60), (SPACED_1S, 1)):
        session.add(Run(id=run_id, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0,
                        starting_cash=1000.0, status="stopped"))
        for i in range(50):
            session.add(Snapshot(run_id=run_id, symbol="BTC-USD",
                                 price=100.0 + (i % 7) - 0.05 * i, volume=1.0, source="test",
                                 created_at=START + timedelta(seconds=spacing * i)))
    session.commit()
    yield session
    session.close()


def test_a_zero_setting_is_named_as_zero_and_as_treated_as_one(db):
    report = run_comparison(db, SPACED_60S, _settings(0))

    assert report.snapshot_count == 50
    assert _cadence_warnings(report) == [
        "Snapshots are a median 60 s apart but POLL_INTERVAL_SECONDS is 0 (treated as 1): "
        "the Sharpe is annualised at the configured cadence (31,536,000/yr), "
        "not the recorded one."
    ]


def test_a_setting_of_one_or_more_keeps_the_existing_text(db):
    report = run_comparison(db, SPACED_60S, _settings(15))

    assert report.snapshot_count == 50
    assert _cadence_warnings(report) == [
        "Snapshots are a median 60 s apart but POLL_INTERVAL_SECONDS is 15: "
        "the Sharpe is annualised at the configured cadence (2,102,400/yr), "
        "not the recorded one."
    ]


def test_one_second_spacing_under_a_zero_setting_is_compared_with_one_second(db):
    # the comparison stays on the clamped interval: 1 s against 1 s, no warning,
    # and no division by the configured zero
    report = run_comparison(db, SPACED_1S, _settings(0))

    assert report.snapshot_count == 50
    assert _cadence_warnings(report) == []
