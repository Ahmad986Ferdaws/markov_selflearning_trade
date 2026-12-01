"""A yfinance quote whose price is NaN or infinite is skipped, not returned.

YFinanceProvider._poll_sync (app/services/ingestion.py) accepted whatever
float(price) produced. A NaN price then failed the NOT NULL constraint on
snapshots.price inside the runner's persist loop, which cost every later
symbol of that poll its snapshot, and an infinite price was persisted as-is.
Such a quote is now skipped with one WARNING naming the symbol, the same
per-symbol rule as for a lookup that raises. A real 0.0 price is still kept.
No network: yf.Ticker is monkeypatched to in-memory doubles.
"""

from __future__ import annotations

import logging

import pandas as pd
import pytest

from app.services import ingestion
from app.services.ingestion import YFinanceProvider


class _FastInfo:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _FakeTicker:
    def __init__(self, fast_info: _FastInfo, history: pd.DataFrame | None = None):
        self.fast_info = fast_info
        self._history = history if history is not None else pd.DataFrame()

    def history(self, **kwargs) -> pd.DataFrame:
        return self._history


def _install(monkeypatch, tickers: dict[str, _FakeTicker]) -> None:
    monkeypatch.setattr(ingestion.yf, "Ticker", lambda symbol: tickers[symbol])


async def _poll(caplog, watchlist):
    with caplog.at_level(logging.WARNING, logger="app.services.ingestion"):
        snaps = await YFinanceProvider().poll(watchlist)
    return snaps, [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(("bad_price", "shown"), [
    (float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "-inf"),
])
async def test_a_non_finite_last_price_skips_only_that_symbol(monkeypatch, caplog, bad_price, shown):
    _install(monkeypatch, {
        "BTC-USD": _FakeTicker(_FastInfo(last_price=50_000.0)),
        "BAD-USD": _FakeTicker(_FastInfo(last_price=bad_price, last_volume=1.0)),
        "ETH-USD": _FakeTicker(_FastInfo(last_price=3_000.0)),
    })

    snaps, warnings = await _poll(caplog, ["BTC-USD", "BAD-USD", "ETH-USD"])

    assert [(s.symbol, s.price) for s in snaps] == [("BTC-USD", 50_000.0), ("ETH-USD", 3_000.0)]
    assert warnings == [f"yfinance returned a non-finite price for BAD-USD: {shown}"]


async def test_a_history_fallback_whose_last_close_is_nan_is_skipped(monkeypatch, caplog):
    bars = pd.DataFrame({"Close": [1.0, 2.0, float("nan")]},
                        index=pd.date_range("2026-01-01", periods=3, freq="min"))
    _install(monkeypatch, {
        "NAN-BAR": _FakeTicker(_FastInfo(), history=bars),
        "BTC-USD": _FakeTicker(_FastInfo(last_price=50_000.0)),
    })

    snaps, warnings = await _poll(caplog, ["NAN-BAR", "BTC-USD"])

    assert [(s.symbol, s.price) for s in snaps] == [("BTC-USD", 50_000.0)]
    assert warnings == ["yfinance returned a non-finite price for NAN-BAR: nan"]


async def test_a_reported_zero_price_and_zero_volume_are_still_kept(monkeypatch, caplog):
    _install(monkeypatch, {"HALTED": _FakeTicker(_FastInfo(last_price=0.0, last_volume=0.0))})

    snaps, warnings = await _poll(caplog, ["HALTED"])

    assert [(s.symbol, s.price, s.volume) for s in snaps] == [("HALTED", 0.0, 0.0)]
    assert warnings == []
