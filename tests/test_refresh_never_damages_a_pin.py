"""load_or_fetch(refresh=True) must never damage the snapshot it replaces.

The pull used to be written straight over the pinned pickle: a frame with a
missing close replaced the pin and only then did evaluate() refuse it, and an
interrupted write left a truncated pickle where the pin was. The pull is now
validated first and written through a temporary file that is renamed into place.

No network: fetch_daily_history is monkeypatched. Everything lives in tmp_path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.data_cache import load_or_fetch


def _frame(n: int = 5, start: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({"Close": start + np.arange(n, dtype=float)}, index=idx)


def _pin(tmp_path) -> tuple:
    path = tmp_path / "BTC-USD_3y.pkl"
    _frame(3).to_pickle(path)
    return path, path.read_bytes()


def _nan_close() -> pd.DataFrame:
    frame = _frame()
    frame.iloc[2, 0] = np.nan
    return frame


def _zero_close() -> pd.DataFrame:
    frame = _frame()
    frame.iloc[0, 0] = 0.0
    return frame


def _infinite_close() -> pd.DataFrame:
    frame = _frame()
    frame.iloc[4, 0] = np.inf
    return frame


def _no_close_column() -> pd.DataFrame:
    return _frame().rename(columns={"Close": "Price"})


def _text_closes() -> pd.DataFrame:
    return _frame().astype({"Close": str})


def _duplicate_date() -> pd.DataFrame:
    frame = _frame()
    frame.index = frame.index[[0, 1, 1, 3, 4]]
    return frame


def _descending_dates() -> pd.DataFrame:
    return _frame().iloc[::-1]


def _integer_index() -> pd.DataFrame:
    return _frame().reset_index(drop=True)


@pytest.mark.parametrize("bad_pull", [
    _nan_close, _zero_close, _infinite_close, _text_closes, _no_close_column, pd.DataFrame,
    _duplicate_date, _descending_dates, _integer_index,
])
def test_a_pull_that_does_not_validate_is_refused_and_the_pin_is_untouched(
        tmp_path, monkeypatch, bad_pull):
    path, pinned_bytes = _pin(tmp_path)
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: bad_pull())
    with pytest.raises(ValueError, match="BTC-USD"):
        load_or_fetch("BTC-USD", years=3, refresh=True, cache_dir=tmp_path)
    assert path.read_bytes() == pinned_bytes
    assert list(tmp_path.iterdir()) == [path]


def test_a_first_pull_that_does_not_validate_pins_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: _nan_close())
    with pytest.raises(ValueError, match="NEW-USD"):
        load_or_fetch("NEW-USD", years=3, cache_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_write_that_fails_midway_leaves_the_old_pin_and_no_temporary(tmp_path, monkeypatch):
    path, pinned_bytes = _pin(tmp_path)
    monkeypatch.setattr(data_cache, "fetch_daily_history",
                        lambda symbol, years: _frame(5, start=200.0))

    def interrupted(self, target, *args, **kwargs):
        with open(target, "wb") as f:
            f.write(b"\x80\x05half a pickle")
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_pickle", interrupted)
    with pytest.raises(OSError, match="disk full"):
        load_or_fetch("BTC-USD", years=3, refresh=True, cache_dir=tmp_path)
    assert path.read_bytes() == pinned_bytes
    assert list(tmp_path.iterdir()) == [path]       # no *.tmp left behind


def test_a_good_pull_still_round_trips_with_the_bytes_to_pickle_writes(tmp_path, monkeypatch):
    cache_dir = tmp_path / "snapshots"
    cache_dir.mkdir()
    path, pinned_bytes = _pin(cache_dir)
    # same protocol, no compression: the bytes a direct to_pickle(path) produces.
    # Taken from an untouched twin, before any comparison warms a frame's caches.
    reference = tmp_path / "reference" / "BTC-USD_3y.pkl"
    reference.parent.mkdir()
    _frame(5, start=200.0).to_pickle(reference)
    fresh = _frame(5, start=200.0)
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda symbol, years: fresh)
    out, source = load_or_fetch("BTC-USD", years=3, refresh=True, cache_dir=cache_dir)
    assert path.read_bytes() == reference.read_bytes() != pinned_bytes
    assert list(cache_dir.iterdir()) == [path]
    assert source == f"fetched:BTC-USD (3y) -> {path}"
    pd.testing.assert_frame_equal(out, fresh)
    pd.testing.assert_frame_equal(pd.read_pickle(path), fresh)
