"""A symbol with an empty intraday history does not stop the symbols after it.

YFinanceProvider._poll_sync (app/services/ingestion.py) skips a symbol that
has no last price and an empty 1-minute history (a pre-open or halted
instrument). The skip was only tested with a watchlist of that one symbol, so
turning the `continue` into a `break` passed the whole suite: a pre-open
symbol listed first could silently starve the rest of the watchlist, the trade
symbol included, for the whole run. No network: yf.Ticker is monkeypatched to
in-memory doubles.
"""

from __future__ import annotations

import logging

import pandas as pd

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


async def test_symbols_after_an_empty_history_still_report_in_watchlist_order(monkeypatch, caplog):
    tickers = {
        "NO-BARS": _FakeTicker(_FastInfo()),                            # no price, no bars
        "BTC-USD": _FakeTicker(_FastInfo(last_price=100.0)),
        "ALSO-EMPTY": _FakeTicker(_FastInfo()),
        "ETH-USD": _FakeTicker(_FastInfo(), history=pd.DataFrame({"Close": [50.0]})),
    }
    monkeypatch.setattr(ingestion.yf, "Ticker", lambda symbol: tickers[symbol])

    with caplog.at_level(logging.WARNING, logger="app.services.ingestion"):
        snaps = await YFinanceProvider().poll(["NO-BARS", "BTC-USD", "ALSO-EMPTY", "ETH-USD"])

    assert [(s.symbol, s.price) for s in snaps] == [("BTC-USD", 100.0), ("ETH-USD", 50.0)]
    assert caplog.records == []                      # an empty history is not an error
