"""Pins for app/services/data_cache.py: the hash that names a run's data and
the snapshot cache that makes a run reproducible offline.

No network. fetch_daily_history is monkeypatched to either explode (a pinned
snapshot must be served) or return a fixed frame (the pull must be pinned).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.data_cache import history_hash, load_or_fetch


def _frame(n: int = 5, start: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"Close": start + np.arange(n, dtype=float)}, index=idx)


# --- history_hash --------------------------------------------------------------
def test_hash_ignores_float_noise_below_the_rounding_precision():
    a = _frame()
    b = a.copy()
    b["Close"] += 1e-10
    assert history_hash(a) == history_hash(b)


def test_hash_changes_when_one_close_moves_by_a_millionth():
    a = _frame()
    b = a.copy()
    b.loc[b.index[2], "Close"] += 1e-6
    assert history_hash(a) != history_hash(b)


def test_hash_changes_when_a_date_moves_even_if_the_values_do_not():
    a = _frame()
    b = a.copy()
    b.index = b.index + pd.Timedelta(days=1)
    assert history_hash(a) != history_hash(b)


def test_hash_depends_only_on_the_close_column():
    a = _frame()
    b = a.copy()
    b["Volume"] = 1.0
    assert history_hash(a) == history_hash(b)


def test_a_single_column_frame_without_close_hashes_like_the_close_series():
    a = _frame()
    b = a.rename(columns={"Close": "Price"})
    assert history_hash(a) == history_hash(b)


def test_a_frame_with_several_columns_and_no_close_is_refused_not_hashed_by_its_labels():
    """squeeze() returns a multi-column frame unchanged, and iterating a frame
    yields its COLUMN NAMES: the old "hash of the data" covered the first two
    dates and the labels 'a' and 'b' and no price at all, so
    history_hash(df) == history_hash(df * 7) held for this frame."""
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [5.0, 4.0, 3.0, 2.0, 1.0]}, index=idx)
    with pytest.raises(ValueError, match="needs a Close column or a single-column frame"):
        history_hash(df)
    with pytest.raises(ValueError, match="needs a Close column or a single-column frame"):
        history_hash(df * 7)
    # adding a Close column makes it hashable again, and the prices now count
    with_close = df.assign(Close=df["a"])
    assert history_hash(with_close) != history_hash(with_close * 7)


# --- load_or_fetch: the pinned path ---------------------------------------------
def _explode(*args, **kwargs):
    raise AssertionError("network fetch attempted while a pinned snapshot exists")


def test_an_existing_snapshot_is_served_without_any_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "fetch_daily_history", _explode)
    frame = _frame()
    frame.to_pickle(tmp_path / "BTC-USD_3y.pkl")
    out, source = load_or_fetch("BTC-USD", years=3, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(out, frame)
    assert source.startswith("cache:")


def test_the_years_argument_selects_a_distinct_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "fetch_daily_history", _explode)
    _frame(3).to_pickle(tmp_path / "BTC-USD_3y.pkl")
    _frame(12).to_pickle(tmp_path / "BTC-USD_12y.pkl")
    three, _ = load_or_fetch("BTC-USD", years=3, cache_dir=tmp_path)
    twelve, _ = load_or_fetch("BTC-USD", years=12, cache_dir=tmp_path)
    assert (len(three), len(twelve)) == (3, 12)


# --- load_or_fetch: the pull-and-pin path -----------------------------------------
def test_refresh_fetches_and_overwrites_the_snapshot(tmp_path, monkeypatch):
    stale, fresh = _frame(3), _frame(5, start=200.0)
    stale.to_pickle(tmp_path / "BTC-USD_3y.pkl")
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: fresh)
    out, source = load_or_fetch("BTC-USD", years=3, refresh=True, cache_dir=tmp_path)
    pd.testing.assert_frame_equal(out, fresh)
    assert source.startswith("fetched:")
    pd.testing.assert_frame_equal(pd.read_pickle(tmp_path / "BTC-USD_3y.pkl"), fresh)


def test_a_first_pull_creates_the_cache_directory_and_is_served_from_then_on(tmp_path, monkeypatch):
    fresh = _frame()
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: fresh)
    cache_dir = tmp_path / "nested" / "snapshots"
    out, source = load_or_fetch("EUR/USD", years=3, cache_dir=cache_dir)
    assert source.startswith("fetched:")
    assert (cache_dir / "EUR_USD_3y.pkl").exists()     # '/' in a symbol is not a path separator
    monkeypatch.setattr(data_cache, "fetch_daily_history", _explode)
    again, source_again = load_or_fetch("EUR/USD", years=3, cache_dir=cache_dir)
    assert source_again.startswith("cache:")
    pd.testing.assert_frame_equal(again, out)
