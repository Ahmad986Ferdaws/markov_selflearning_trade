"""load_or_fetch pins only settled daily bars.

A pull made during a UTC day includes that day's bar, whose close is still
moving. Pinning it stores a price that the finished day will not have. The
bar dated today (UTC) or later is dropped before the pull is written; a pull
that is already settled is written unchanged; a pull with no settled bar is
refused and the old pin stays.

No network: fetch_daily_history and _utc_today are monkeypatched. Everything
lives in tmp_path.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.data_cache import load_or_fetch

TODAY = date(2024, 1, 5)


def _frame(start: str, end: str) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="D")
    return pd.DataFrame({"Close": 100.0 + np.arange(len(idx), dtype=float)}, index=idx)


@pytest.fixture(autouse=True)
def _fixed_today(monkeypatch):
    monkeypatch.setattr(data_cache, "_utc_today", lambda: TODAY)


def test_todays_unfinished_bar_is_dropped_from_the_pin_and_from_the_returned_frame(
        tmp_path, monkeypatch):
    pulled = _frame("2024-01-01", "2024-01-05")
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: pulled)
    out, source = load_or_fetch("BTC-USD", years=3, cache_dir=tmp_path)
    path = tmp_path / "BTC-USD_3y.pkl"
    settled = _frame("2024-01-01", "2024-01-04")
    assert out.index[-1] == pd.Timestamp("2024-01-04")
    pd.testing.assert_frame_equal(out, settled, check_freq=False)
    pd.testing.assert_frame_equal(pd.read_pickle(path), settled, check_freq=False)
    assert source == f"fetched:BTC-USD (3y) -> {path}"
    assert list(tmp_path.iterdir()) == [path]


def test_an_already_settled_pull_is_pinned_unchanged(tmp_path, monkeypatch):
    reference = tmp_path / "reference" / "BTC-USD_3y.pkl"
    reference.parent.mkdir()
    _frame("2024-01-01", "2024-01-04").to_pickle(reference)
    pulled = _frame("2024-01-01", "2024-01-04")
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: pulled)
    cache_dir = tmp_path / "snapshots"
    out, _ = load_or_fetch("BTC-USD", years=3, cache_dir=cache_dir)
    path = cache_dir / "BTC-USD_3y.pkl"
    assert out is pulled
    assert path.read_bytes() == reference.read_bytes()
    pd.testing.assert_frame_equal(pd.read_pickle(path), pulled)


def test_a_pull_with_no_settled_bar_is_refused_and_the_old_pin_survives(tmp_path, monkeypatch):
    path = tmp_path / "BTC-USD_3y.pkl"
    _frame("2024-01-01", "2024-01-03").to_pickle(path)
    pinned_bytes = path.read_bytes()
    monkeypatch.setattr(data_cache, "fetch_daily_history",
                        lambda symbol, years: _frame("2024-01-05", "2024-01-05"))
    with pytest.raises(ValueError,
                       match="^refusing to pin the pull for BTC-USD: no settled daily bar$"):
        load_or_fetch("BTC-USD", years=3, refresh=True, cache_dir=tmp_path)
    assert path.read_bytes() == pinned_bytes
    assert list(tmp_path.iterdir()) == [path]


def test_a_cached_pin_that_ends_today_is_read_back_untrimmed(tmp_path, monkeypatch):
    path = tmp_path / "BTC-USD_3y.pkl"
    pinned = _frame("2024-01-01", "2024-01-05")
    pinned.to_pickle(path)

    def no_network(symbol, years):
        raise AssertionError("a pinned snapshot must not be re-pulled")

    monkeypatch.setattr(data_cache, "fetch_daily_history", no_network)
    out, source = load_or_fetch("BTC-USD", years=3, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(out, pinned)
    assert source == f"cache:{path}"
