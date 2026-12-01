"""Suite-wide fixtures: every test runs from the repository root, offline.

Two autouse fixtures, both function-scoped:

* The pinned snapshots (`data/snapshots/`) and the committed run records
  (`results/`) are addressed by cwd-relative paths in the code under test, so
  a suite started from any other directory would miss them - and a missing
  snapshot makes `load_or_fetch` download a fresh one and write it under the
  current directory. Each test therefore starts in the repository root. A
  test that needs another directory still calls `monkeypatch.chdir(tmp_path)`
  itself; that runs after this fixture and is undone with it.

* The suite is offline by contract (tests/README.md). Opening a socket
  connection fails the test instead of silently reaching yfinance or a
  provider. FastAPI's TestClient and the asyncio loop never call
  `socket.connect`, so nothing legitimate is affected.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _run_from_repository_root(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.fixture(autouse=True)
def _refuse_network_connections(monkeypatch):
    def refuse(self, address, *args, **kwargs):
        raise AssertionError(f"test opened a network connection: {address!r}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
