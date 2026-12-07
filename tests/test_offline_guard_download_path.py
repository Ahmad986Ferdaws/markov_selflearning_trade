"""The offline guard in conftest.py covers the yfinance download path.

yfinance's default transport is curl_cffi, whose libcurl connects in native
code, so patching `socket.socket.connect` alone does not stop a download: a
test that calls `load_or_fetch` with its snapshot missing would pull the
history and write a new pickle before any assertion ran. These tests pin the
two layers that close that path - the yfinance entry points the app calls and
the curl_cffi transfer calls underneath them - and that a refused download
leaves nothing on disk.

Nothing here reaches the network, with or without the guard: every test first
proves the guard is installed (an identity check, or a call on a bare
`object()` that cannot reach libcurl) and stops there if it is not.
"""

from __future__ import annotations

import curl_cffi
import pandas as pd
import pytest
import yfinance.multi
import yfinance.ticker
from curl_cffi import requests as curl_requests

from app.services import ingestion, regime
from app.services.data_cache import load_or_fetch
from app.services.regime import fetch_daily_history

OFFLINE = "test opened a network connection"


def _require_entry_point_guard() -> None:
    """Fail here, before anything real is called, if the entry points are live."""
    assert regime.yf.download is not yfinance.multi.download, "yfinance.download is unguarded"
    assert ingestion.yf.Ticker is not yfinance.ticker.Ticker, "yfinance.Ticker is unguarded"


# --- the entry points the app calls ----------------------------------------------
def test_the_daily_history_download_is_refused_with_the_offline_error():
    _require_entry_point_guard()
    with pytest.raises(AssertionError, match=rf"{OFFLINE}: yfinance\.download\('BTC-USD'\)"):
        fetch_daily_history("BTC-USD")


def test_a_missing_snapshot_is_refused_and_nothing_is_written(tmp_path, monkeypatch):
    _require_entry_point_guard()
    monkeypatch.chdir(tmp_path)                 # no data/snapshots/ here: the cache misses
    with pytest.raises(AssertionError, match=rf"{OFFLINE}: yfinance\.download\('BTC-USD'\)"):
        load_or_fetch("BTC-USD", years=3)
    assert list(tmp_path.iterdir()) == []       # not even the cache directory


def test_the_quote_lookup_is_refused_with_the_offline_error():
    _require_entry_point_guard()
    with pytest.raises(AssertionError, match=rf"{OFFLINE}: yfinance\.Ticker\('BTC-USD'\)"):
        ingestion.yf.Ticker("BTC-USD")


def test_a_test_that_patches_the_download_itself_still_wins(monkeypatch):
    frame = pd.DataFrame({"Close": [1.0, 2.0]})
    monkeypatch.setattr(regime.yf, "download", lambda symbol, **kwargs: frame)
    assert fetch_daily_history("FAKE-USD") is frame


# --- the transport underneath -----------------------------------------------------
def test_the_curl_transfer_calls_are_refused_before_libcurl():
    # A bare object() has no curl handle: unguarded, these raise AttributeError
    # on the first attribute access and never reach native code.
    with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi"):
        curl_cffi.Curl.perform(object())
    with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi"):
        curl_cffi.AsyncCurl.add_handle(object(), object())


def test_a_curl_session_request_is_refused_with_the_offline_error():
    with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi"):
        curl_cffi.Curl.perform(object())        # guard present, or stop before the request
    with curl_requests.Session() as session:
        with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi Curl transfer"):
            session.get("https://offline.invalid/")


async def test_an_async_curl_session_request_is_refused_with_the_offline_error():
    with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi"):
        curl_cffi.AsyncCurl.add_handle(object(), object())   # guard present, or stop here
    async with curl_requests.AsyncSession() as session:
        with pytest.raises(AssertionError, match=f"{OFFLINE}: curl_cffi AsyncCurl transfer"):
            await session.get("https://offline.invalid/")
