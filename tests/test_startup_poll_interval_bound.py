"""The web app refuses to start when POLL_INTERVAL_SECONDS is below 1
(app/main.py lifespan).

run_loop (app/services/runner.py) hands the interval straight to
asyncio.sleep, which treats 0 and negative values as "yield once": a run
started on such a server would poll its provider and insert snapshot rows back
to back. The bound sits on the one surface that starts runs, not on Settings
(tests drive run_loop directly with an interval of 0 to stay fast), and the
refusal comes before init_db, so no database is touched.

Offline: init_db is replaced by a recorder so no database file is created, and
app.main.get_settings by a Settings built from code defaults.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings


@pytest.fixture
def init_calls(monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(main, "init_db", lambda: calls.append(True))
    return calls


@pytest.mark.parametrize("interval", [0, -5])
def test_the_app_refuses_to_start_below_one_second_and_never_opens_the_database(
        monkeypatch, init_calls, interval):
    settings = Settings(_env_file=None, poll_interval_seconds=interval)
    monkeypatch.setattr(main, "get_settings", lambda: settings)

    with pytest.raises(RuntimeError,
                       match=rf"POLL_INTERVAL_SECONDS must be at least 1, got {interval}: "
                             r"a run would poll its provider with no pause"):
        with TestClient(main.create_app()):
            pytest.fail("the app started")      # pragma: no cover

    assert init_calls == []


def test_an_interval_of_one_second_starts_the_app(monkeypatch, init_calls):
    settings = Settings(_env_file=None, poll_interval_seconds=1)
    monkeypatch.setattr(main, "get_settings", lambda: settings)

    with TestClient(main.create_app()) as client:
        assert client.get("/health").status_code == 200

    assert init_calls == [True]


def test_the_default_interval_starts_the_app(monkeypatch, init_calls):
    settings = Settings(_env_file=None)
    assert settings.poll_interval_seconds == 15
    monkeypatch.setattr(main, "get_settings", lambda: settings)

    with TestClient(main.create_app()) as client:
        assert client.get("/health").status_code == 200

    assert init_calls == [True]
