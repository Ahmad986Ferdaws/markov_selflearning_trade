"""The web app says so, once, at startup when ALLOW_LEGACY_AGENT_API is on
(app/main.py lifespan).

The opt-in re-enables the two web paths that can spend the user's
ANTHROPIC_API_KEY (POST /runs with strategy "agent", and the agent leg of
GET /runs/{id}/comparison). Each call is capped, but every unauthenticated
request starts a new allowance, and nothing on the running server said the
guard was off. The default stays False and logs nothing.

Offline: init_db is patched out so no database file is created, and
app.main.get_settings is replaced with a Settings built from code defaults.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.config import Settings

MESSAGE = ("ALLOW_LEGACY_AGENT_API=true: POST /runs and GET /runs/{id}/comparison "
           "can spend ANTHROPIC_API_KEY; keep this server local")


@pytest.fixture
def start_app(monkeypatch, caplog):
    """Start and stop the app under the given Settings; return app.main's log records."""
    monkeypatch.setattr(main, "init_db", lambda: None)

    def start(settings: Settings) -> list[logging.LogRecord]:
        monkeypatch.setattr(main, "get_settings", lambda: settings)
        caplog.set_level(logging.DEBUG, logger="app.main")
        with TestClient(main.create_app()) as client:
            assert client.get("/health").status_code == 200
        return [r for r in caplog.records if r.name == "app.main"]

    return start


def test_startup_with_the_opt_in_logs_exactly_one_warning(start_app):
    records = start_app(Settings(_env_file=None, allow_legacy_agent_api=True))

    assert [r.levelno for r in records] == [logging.WARNING]
    assert records[0].getMessage() == MESSAGE


def test_startup_with_the_default_settings_logs_no_warning(start_app):
    settings = Settings(_env_file=None)
    assert settings.allow_legacy_agent_api is False         # the default stays off

    assert start_app(settings) == []
