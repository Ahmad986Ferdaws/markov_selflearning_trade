"""history_hash names the same prices the same way whatever their dtype.

evaluate() accepts integer and float32 closes and converts them to float64
before computing a return, but history_hash (app/services/data_cache.py)
turned the raw column into text: 100 became "100" as int64 and "100.0" as
float64, so three frames that evaluate identically got three data hashes,
against the glossary's "Same hash, same data". The column is now cast to
float before it is rounded and written out.

No committed hash may move: every pinned snapshot is float64, and the last
test rebuilds the pre-change blob (no cast) for each one and compares.

Offline: hand-built frames and the pickles under data/snapshots.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from app.services.data_cache import history_hash

SNAPSHOTS = Path("data/snapshots")
PINNED = sorted(SNAPSHOTS.glob("*.pkl"))


def _frame(dtype: str) -> pd.DataFrame:
    idx = pd.date_range("2020-01-01", periods=3, freq="D")
    return pd.DataFrame({"Close": pd.Series([100, 101, 102], index=idx, dtype=dtype)})


def _hash_without_the_cast(history: pd.DataFrame) -> str:
    """history_hash as it was before the cast: the rounded column, stringified as it is."""
    closes = history["Close"].round(8)
    blob = "|".join(f"{d}:{v}" for d, v in zip(closes.index.astype(str), closes.astype(str)))
    return hashlib.sha256(blob.encode()).hexdigest()


@pytest.mark.parametrize("dtype", ["int64", "int32", "uint16", "float32"])
def test_whole_number_closes_hash_the_same_as_their_float64_form(dtype):
    assert _frame(dtype)["Close"].dtype == dtype

    assert history_hash(_frame(dtype)) == history_hash(_frame("float64"))


def test_the_float64_hash_of_the_small_frame_is_the_one_it_always_was():
    assert history_hash(_frame("float64")) == _hash_without_the_cast(_frame("float64"))
    assert history_hash(_frame("float64")).startswith("4de3bd5f")


def test_different_integer_prices_still_hash_apart():
    other = _frame("int64")
    other.iloc[1, 0] = 111

    assert history_hash(other) != history_hash(_frame("int64"))


@pytest.mark.parametrize("name, prefix", [
    ("BTC-USD_3y.pkl", "4a150b23b35e"),
    ("SPY_3y.pkl", "8777a7002bd5"),
])
def test_the_headline_snapshots_keep_their_published_hash(name, prefix):
    assert history_hash(pd.read_pickle(SNAPSHOTS / name)).startswith(prefix)


def test_there_are_pinned_snapshots_to_check():
    assert len(PINNED) >= 2


@pytest.mark.parametrize("path", PINNED, ids=[p.name for p in PINNED])
def test_no_committed_snapshot_changes_its_hash(path):
    history = pd.read_pickle(path)
    assert history["Close"].dtype == "float64"

    assert history_hash(history) == _hash_without_the_cast(history)
