"""CreateRunRequest (app/schemas/runs.py) refuses a symbol that contains a comma.

The watchlist is stored as one comma-joined string and split on commas when
it is read back, so a single entry 'BTC-USD,ETH-USD' became two polled
symbols while trade_symbol stayed the unsplit string that is never polled:
the run could never trade. A comma in a watchlist entry or in trade_symbol is
now a pydantic ValidationError, which the web layer turns into a 422.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.models.base import Base
from app.models.entities import Run
from app.schemas.runs import CreateRunRequest


@pytest.mark.parametrize("watchlist", [["BTC-USD,ETH-USD"], ["BTC-USD", " ETH-USD, "], [","]])
def test_a_watchlist_entry_with_a_comma_is_a_validation_error(watchlist):
    with pytest.raises(ValidationError, match="must not contain a comma"):
        CreateRunRequest(watchlist=watchlist)


def test_the_error_names_the_offending_watchlist_entry():
    with pytest.raises(ValidationError, match="watchlist entry 'BTC-USD,ETH-USD' must not contain a comma"):
        CreateRunRequest(watchlist=["BTC-USD,ETH-USD"])


def test_a_trade_symbol_with_a_comma_is_a_validation_error():
    with pytest.raises(ValidationError, match="trade_symbol 'BTC-USD,ETH-USD' must not contain a comma"):
        CreateRunRequest(watchlist=["BTC-USD"], trade_symbol="BTC-USD,ETH-USD")


def test_separate_comma_free_entries_still_validate():
    body = CreateRunRequest(watchlist=["BTC-USD", "ETH-USD"], trade_symbol="ETH-USD")
    assert body.watchlist == ["BTC-USD", "ETH-USD"]
    assert body.trade_symbol == "ETH-USD"


def test_post_runs_with_a_comma_entry_is_a_422_and_creates_no_row(monkeypatch):
    from app.api.routes import runs as runs_module
    from app.dependencies import get_db_dep, get_settings_dep
    from app.main import app

    started: list[int] = []
    monkeypatch.setattr(runs_module, "start_run_task",
                        lambda run_id, settings: started.append(run_id))
    engine = create_engine("sqlite:///:memory:",
                           connect_args={"check_same_thread": False},
                           poolclass=StaticPool)
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    app.dependency_overrides[get_db_dep] = lambda: db
    app.dependency_overrides[get_settings_dep] = lambda: Settings()
    try:
        resp = TestClient(app).post("/runs", json={"watchlist": ["BTC-USD,ETH-USD"]})

        assert resp.status_code == 422                      # was a 200 whose run could never trade
        assert "must not contain a comma" in resp.text
        assert db.query(Run).count() == 0
        assert started == []
    finally:
        app.dependency_overrides.clear()
        db.close()
