"""regime-cli upper-cases its symbol, from --symbol or REGIME_SYMBOL, as evaluate-cli does.

Only the flag was stripped and neither source was upper-cased, so `--symbol spy`
read SPY_3y.pkl on a case-insensitive filesystem but titled the report "spy",
and on a case-sensitive one found no snapshot and went to the network to pin a
second file. run_phase0_report is replaced by a capture, so no report is
computed and nothing is read from disk.
"""

from __future__ import annotations

import pytest

from app.cli import regime as cli
from app.config import Settings


@pytest.fixture
def captured(monkeypatch):
    calls: list[dict] = []

    def fake_report(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    monkeypatch.setattr(cli, "run_phase0_report", fake_report)
    return calls


def _use_symbol(monkeypatch, regime_symbol: str) -> None:
    settings = Settings(_env_file=None, regime_symbol=regime_symbol)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


def test_a_lower_case_padded_flag_is_forwarded_upper_case(monkeypatch, captured):
    _use_symbol(monkeypatch, "BTC-USD")
    cli.main(["--symbol", " spy "])
    [kwargs] = captured
    assert kwargs["symbol"] == "SPY"


@pytest.mark.parametrize("value", ["eth-usd", " Eth-Usd "], ids=["lower", "padded-mixed"])
def test_a_lower_case_settings_symbol_is_forwarded_upper_case(monkeypatch, captured, value):
    _use_symbol(monkeypatch, value)
    cli.main([])
    [kwargs] = captured
    assert kwargs["symbol"] == "ETH-USD"


def test_an_upper_case_symbol_with_punctuation_is_unchanged(monkeypatch, captured):
    _use_symbol(monkeypatch, "BTC-USD")
    cli.main(["--symbol", "EURUSD=X"])
    [kwargs] = captured
    assert kwargs["symbol"] == "EURUSD=X"
