"""CreateRunRequest (app/schemas/runs.py) refuses a symbol with unprintable
characters.

A watchlist entry is stored and then polled as it was sent. A lone surrogate
('\\ud800') passed the validators and failed when the row was written (a 500);
an entry with a NUL in it ('a\\x00b') was accepted and started a run polling a
symbol no provider can quote, forever. Both validators now require
str.isprintable() and name the entry with ascii() so the message stays ASCII.

The lone surrogate is asserted on the model only: over HTTP FastAPI's default
422 body echoes the input, which cannot be encoded.

Offline: the HTTP test uses an in-memory StaticPool database through dependency
overrides and replaces start_run_task with a recorder, so no loop starts.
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


@pytest.mark.parametrize("entry", ["\ud800", "a\x00b", "BTC\nUSD"])
def test_a_watchlist_entry_with_an_unprintable_character_is_a_validation_error(entry):
    with pytest.raises(ValidationError, match="must contain only printable characters"):
        CreateRunRequest(watchlist=[entry])


@pytest.mark.parametrize("symbol", ["\ud800", "a\x00b", "BTC\nUSD"])
def test_a_trade_symbol_with_an_unprintable_character_is_a_validation_error(symbol):
    with pytest.raises(ValidationError, match="must contain only printable characters"):
        CreateRunRequest(watchlist=["BTC-USD"], trade_symbol=symbol)


def test_the_error_names_the_entry_in_ascii():
    with pytest.raises(ValidationError) as caught:
        CreateRunRequest(watchlist=["\ud800"])
    message = caught.value.errors()[0]["msg"]
    assert r"watchlist entry '\ud800' must contain only printable characters" in message
    assert message.isascii()

    with pytest.raises(ValidationError) as caught:
        CreateRunRequest(watchlist=["BTC-USD"], trade_symbol="a\x00b")
    message = caught.value.errors()[0]["msg"]
    assert r"trade_symbol 'a\x00b' must contain only printable characters" in message
    assert message.isascii()


@pytest.mark.parametrize("symbol", ["BTC-USD", "EURUSD=X", "^GSPC", "BRK.B"])
def test_ordinary_ticker_punctuation_still_validates(symbol):
    body = CreateRunRequest(watchlist=[symbol], trade_symbol=symbol)
    assert body.watchlist == [symbol]
    assert body.trade_symbol == symbol


def test_post_runs_with_a_nul_in_an_entry_is_a_422_and_starts_no_run(monkeypatch):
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
        resp = TestClient(app).post("/runs", content='{"watchlist":["a\\u0000b"]}',
                                    headers={"content-type": "application/json"})

        assert resp.status_code == 422                      # was a 200 and a run polling 'a\x00b'
        assert "must contain only printable characters" in resp.text
        assert db.query(Run).count() == 0
        assert started == []
    finally:
        app.dependency_overrides.clear()
