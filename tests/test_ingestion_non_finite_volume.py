"""A yfinance quote whose volume is NaN or infinite keeps its price; the volume is unreported.

NormalizedSnapshot.volume refuses NaN/inf (app/schemas/snapshot.py), and
YFinanceProvider._poll_sync built the snapshot with float(last_volume) inside
the per-symbol try, so a NaN volume raised a ValidationError and the symbol's
good price was thrown away. The volume is now recorded as None ("not
reported") with one WARNING naming the symbol; a real 0.0 volume stays 0.0.
No network: yf.Ticker is monkeypatched to in-memory doubles.
"""

from __future__ import annotations

import logging

import pytest

from app.services import ingestion
from app.services.ingestion import YFinanceProvider


class _FastInfo:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class _FakeTicker:
    def __init__(self, fast_info: _FastInfo):
        self.fast_info = fast_info


def _install(monkeypatch, tickers: dict[str, _FakeTicker]) -> None:
    monkeypatch.setattr(ingestion.yf, "Ticker", lambda symbol: tickers[symbol])


async def _poll(caplog, watchlist):
    with caplog.at_level(logging.WARNING, logger="app.services.ingestion"):
        snaps = await YFinanceProvider().poll(watchlist)
    return snaps, [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(("bad_volume", "shown"), [
    (float("nan"), "nan"), (float("inf"), "inf"), (float("-inf"), "-inf"),
])
async def test_a_non_finite_volume_keeps_the_price_and_records_no_volume(monkeypatch, caplog, bad_volume, shown):
    _install(monkeypatch, {"BTC-USD": _FakeTicker(_FastInfo(last_price=100.0, last_volume=bad_volume))})

    snaps, warnings = await _poll(caplog, ["BTC-USD"])

    assert [(s.symbol, s.price, s.volume) for s in snaps] == [("BTC-USD", 100.0, None)]
    assert warnings == [f"yfinance returned a non-finite volume for BTC-USD: {shown}"]


async def test_a_reported_zero_volume_is_still_zero(monkeypatch, caplog):
    _install(monkeypatch, {"BTC-USD": _FakeTicker(_FastInfo(last_price=100.0, last_volume=0.0))})

    snaps, warnings = await _poll(caplog, ["BTC-USD"])

    assert [(s.symbol, s.price, s.volume) for s in snaps] == [("BTC-USD", 100.0, 0.0)]
    assert snaps[0].volume is not None
    assert warnings == []


async def test_a_nan_volume_does_not_touch_another_symbol_in_the_watchlist(monkeypatch, caplog):
    _install(monkeypatch, {
        "BTC-USD": _FakeTicker(_FastInfo(last_price=100.0, last_volume=float("nan"))),
        "ETH-USD": _FakeTicker(_FastInfo(last_price=3_000.0, last_volume=12.5)),
    })

    snaps, warnings = await _poll(caplog, ["BTC-USD", "ETH-USD"])

    assert [(s.symbol, s.price, s.volume) for s in snaps] == [
        ("BTC-USD", 100.0, None),
        ("ETH-USD", 3_000.0, 12.5),
    ]
    assert warnings == ["yfinance returned a non-finite volume for BTC-USD: nan"]
