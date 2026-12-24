"""regime-cli refuses a blank REGIME_SYMBOL from the environment, as evaluate-cli does.

A blank --symbol was already a usage error, but REGIME_SYMBOL="   " in .env
was stripped to "" and forwarded: the report was asked for an empty ticker and
ended in "could not build the report for : No objects to concatenate". The
setting is now refused by name before the report is attempted.
run_phase0_report is replaced by a recorder, so no report is computed and
nothing is read from disk.
"""

from __future__ import annotations

import pytest

from app.cli import regime as cli
from app.config import Settings


@pytest.fixture
def calls(monkeypatch):
    recorded: list[dict] = []

    def fake_report(**kwargs):
        recorded.append(kwargs)
        return "REPORT"

    monkeypatch.setattr(cli, "run_phase0_report", fake_report)
    return recorded


def _settings(monkeypatch, regime_symbol: str) -> None:
    monkeypatch.setattr(cli, "get_settings",
                        lambda: Settings(_env_file=None, regime_symbol=regime_symbol))


@pytest.mark.parametrize("regime_symbol", ["   ", ""], ids=["spaces", "empty"])
def test_a_blank_setting_is_a_usage_error_and_no_report_is_attempted(monkeypatch, calls, capsys,
                                                                    regime_symbol):
    _settings(monkeypatch, regime_symbol)

    with pytest.raises(SystemExit) as exc:
        cli.main([])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "REGIME_SYMBOL must not be empty" in captured.err
    assert captured.out == ""
    assert calls == []


def test_a_padded_lower_case_setting_is_cleaned_up_and_used(monkeypatch, calls, capsys):
    _settings(monkeypatch, " btc-usd ")

    cli.main([])

    [kwargs] = calls
    assert kwargs["symbol"] == "BTC-USD"
    assert capsys.readouterr().out == "REPORT\n"


def test_a_symbol_flag_still_wins_over_a_blank_setting(monkeypatch, calls):
    _settings(monkeypatch, "   ")

    cli.main(["--symbol", "eth-usd"])

    [kwargs] = calls
    assert kwargs["symbol"] == "ETH-USD"


def test_a_blank_flag_keeps_its_own_message(monkeypatch, calls, capsys):
    _settings(monkeypatch, "   ")

    with pytest.raises(SystemExit) as exc:
        cli.main(["--symbol", "  "])

    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--symbol must not be blank" in err
    assert "REGIME_SYMBOL" not in err
    assert calls == []
