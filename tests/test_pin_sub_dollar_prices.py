"""A history of sub-dollar closes is a valid pull and can be pinned.

`data_cache._require_pinnable` accepts a Close column that is finite and
positive. tests/test_require_pinnable_messages.py accepts only a frame around
100.0 and refuses zero and negatives, so nothing said a price between 0 and 1
is valid: a guard of `closes > 1` would refuse DOGE-USD and most FX crosses
quoted under 1 with the suite still green.

Offline: the fetch is replaced by an in-memory frame and the pin is written
only under tmp_path.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from app.services import data_cache
from app.services.data_cache import _require_pinnable, load_or_fetch


def _frame(closes: list[float]) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


@pytest.mark.parametrize(
    "closes",
    [[0.07, 0.065, 0.081], [1.0, 0.999, 1.001], [1e-6, 2e-6]],
    ids=["sub-dollar", "around-one", "micro-price"],
)
def test_positive_closes_at_or_below_one_are_pinnable(closes):
    assert _require_pinnable(_frame(closes), "DOGE-USD") is None


def test_a_zero_close_among_sub_dollar_closes_is_still_refused():
    with pytest.raises(ValueError, match="every Close must be finite and positive"):
        _require_pinnable(_frame([0.07, 0.0, 0.081]), "DOGE-USD")


def test_load_or_fetch_pins_a_sub_dollar_history_as_it_was_pulled(tmp_path, monkeypatch):
    pulled = _frame([0.07, 0.065, 0.081])
    monkeypatch.setattr(data_cache, "fetch_daily_history", lambda *args, **kwargs: pulled.copy())
    monkeypatch.setattr(data_cache, "_utc_today", lambda: date(2024, 6, 1))

    history, source = load_or_fetch("DOGE-USD", years=1, cache_dir=tmp_path)

    assert source.startswith("fetched:DOGE-USD (1y)")
    pd.testing.assert_frame_equal(history, pulled)
    pinned = tmp_path / "DOGE-USD_1y.pkl"
    assert pinned.is_file()
    pd.testing.assert_frame_equal(pd.read_pickle(pinned), pulled)
