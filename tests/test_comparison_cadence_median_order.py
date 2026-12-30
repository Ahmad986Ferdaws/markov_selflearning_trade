"""The cadence warning's median is taken over the SORTED snapshot gaps.

run_comparison (app/services/comparison.py) sorts the gaps between consecutive
trade-symbol snapshots before it takes the middle one. Every other cadence
test stores its gaps already in ascending order, so reading the middle gap in
time order instead would pass them all. The two runs here have their odd gap
in the middle (15, 300, 15) and (300, 15, 300), where the middle value in time
order is not the median.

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
# gaps in time order (15, 300, 15): sorted median 15 s, middle-in-time 300 s
MOSTLY_15S, MOSTLY_15S_OFFSETS = 1, (0, 15, 315, 330)
# gaps in time order (300, 15, 300): sorted median 300 s, middle-in-time 15 s
MOSTLY_300S, MOSTLY_300S_OFFSETS = 2, (0, 300, 315, 615)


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
    for run_id, offsets in ((MOSTLY_15S, MOSTLY_15S_OFFSETS),
                            (MOSTLY_300S, MOSTLY_300S_OFFSETS)):
        session.add(Run(id=run_id, watchlist="BTC-USD", trade_symbol="BTC-USD", cash=1000.0,
                        starting_cash=1000.0, status="stopped"))
        for i, offset in enumerate(offsets):
            session.add(Snapshot(run_id=run_id, symbol="BTC-USD", price=100.0 + i, volume=1.0,
                                 source="test", created_at=START + timedelta(seconds=offset)))
    session.commit()
    yield session
    session.close()


def test_a_long_gap_in_the_middle_of_short_ones_is_not_the_median(db):
    # read in time order the middle gap is 300 s, which would warn
    # "median 300 s apart" against a 15 s setting
    report = run_comparison(db, MOSTLY_15S, _settings(15))

    assert report.snapshot_count == 4
    assert _cadence_warnings(report) == []


def test_a_run_of_mostly_short_gaps_is_warned_about_at_its_short_median(db):
    warnings = _cadence_warnings(run_comparison(db, MOSTLY_15S, _settings(300)))

    assert len(warnings) == 1
    assert warnings[0].startswith("Snapshots are a median 15 s apart")


def test_a_short_gap_in_the_middle_of_long_ones_is_not_the_median(db):
    # read in time order the middle gap is 15 s, which would warn
    # "median 15 s apart" against a 300 s setting
    report = run_comparison(db, MOSTLY_300S, _settings(300))

    assert report.snapshot_count == 4
    assert _cadence_warnings(report) == []


def test_a_run_of_mostly_long_gaps_is_warned_about_at_its_long_median(db):
    warnings = _cadence_warnings(run_comparison(db, MOSTLY_300S, _settings(15)))

    assert len(warnings) == 1
    assert warnings[0].startswith("Snapshots are a median 300 s apart")
