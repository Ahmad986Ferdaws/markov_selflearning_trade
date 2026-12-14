"""Suite-wide fixtures: every test runs from the repository root, offline.

Four autouse fixtures, all function-scoped. Two are documented on the
fixtures themselves: one builds Settings from the code defaults (no .env, no
exported variables) and one clears the FastAPI dependency overrides a test
left on the shared app. The other two:

* The pinned snapshots (`data/snapshots/`) and the committed run records
  (`results/`) are addressed by cwd-relative paths in the code under test, so
  a suite started from any other directory would miss them - and a missing
  snapshot makes `load_or_fetch` download a fresh one and write it under the
  current directory. Each test therefore starts in the repository root. A
  test that needs another directory still calls `monkeypatch.chdir(tmp_path)`
  itself; that runs after this fixture and is undone with it.

* The suite is offline by contract (tests/README.md). Reaching the network
  fails the test instead of silently reaching yfinance or a provider. Three
  layers raise the same `AssertionError`:

  - `socket.socket.connect` / `connect_ex`, for everything that connects from
    Python (httpx, requests, websockets). FastAPI's TestClient and the asyncio
    loop never call `socket.connect`, so nothing legitimate is affected.
  - `curl_cffi`'s `Curl.perform` and `AsyncCurl.add_handle`. yfinance's
    default transport is curl_cffi, whose libcurl opens its connections in
    native code and never passes through `socket.socket`; these two methods
    are the last Python frames before `curl_easy_perform` and
    `curl_multi_add_handle`.
  - `yfinance.download` and `yfinance.Ticker`, the two entry points the app
    calls (app/services/regime.py, app/services/ingestion.py).
    `yfinance.download` catches every exception per ticker and hands back an
    empty frame, so a refused transfer alone would surface as "No data
    returned for ..." rather than as the offline error.

  A test that monkeypatches `yf.download` or `yf.Ticker` itself still wins:
  its patch is applied after this fixture and both are undone together.

  curl_cffi is imported here when it is installed (about 0.05 s once, and
  nothing when yfinance has already loaded it). yfinance is NOT imported here
  (about 0.4 s on a narrowed run that never touches it): its entry points are
  patched when the module is already loaded at test setup, which collection
  guarantees for a full run. If a narrowed run first imports yfinance inside
  a test body, the transport layer still refuses the transfer.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pytest

from app.config import Settings, get_settings

ROOT = Path(__file__).resolve().parent.parent
OFFLINE = "test opened a network connection"


@pytest.fixture(autouse=True)
def _isolate_settings_from_dot_env_and_environment(monkeypatch):
    """Build every Settings from the code defaults, not the developer's shell.

    Settings reads `.env` relative to the cwd, and every test runs from the
    repository root, where the README quick start creates one; exported
    variables such as FEE_PCT or ALLOW_LEGACY_AGENT_API leak in the same way.
    Each field's variable is removed and the env file is switched off for the
    test; get_settings' cache is cleared on both sides. A test that sets a
    variable itself (monkeypatch.setenv) still wins: its patch runs after this.
    """
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _run_from_repository_root(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.fixture(autouse=True)
def _clear_dependency_overrides():
    """Drop the FastAPI dependency overrides a test left on the shared app.

    Many API tests set `app.dependency_overrides` on the module-level app and
    never clear it, so a later test would silently get their Settings and
    in-memory database. app.main is not imported here: a test that never
    loaded it has nothing to clear.
    """
    yield
    main = sys.modules.get("app.main")
    if main is not None:
        main.app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def _refuse_network_connections(monkeypatch):
    def refuse(self, address, *args, **kwargs):
        raise AssertionError(f"{OFFLINE}: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)

    def refuse_transfer(self, *args, **kwargs):
        raise AssertionError(f"{OFFLINE}: curl_cffi {type(self).__name__} transfer")

    try:
        import curl_cffi
    except ImportError:  # yfinance then falls back to `requests`: the socket layer
        pass
    else:
        monkeypatch.setattr(curl_cffi.Curl, "perform", refuse_transfer)
        monkeypatch.setattr(curl_cffi.AsyncCurl, "add_handle", refuse_transfer)

    def refuse_entry_point(name):
        def refused(target=None, *args, **kwargs):
            raise AssertionError(f"{OFFLINE}: yfinance.{name}({target!r})")

        return refused

    yfinance = sys.modules.get("yfinance")
    if yfinance is not None:
        monkeypatch.setattr(yfinance, "download", refuse_entry_point("download"))
        monkeypatch.setattr(yfinance, "Ticker", refuse_entry_point("Ticker"))
