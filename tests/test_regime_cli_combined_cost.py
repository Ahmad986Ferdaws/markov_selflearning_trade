"""regime-cli refuses a fee and slippage that together reach 100 percent.

Each rate was checked to be in [0, 100) but not their sum, which the daily
engine refuses: at 60 + 60 the walk-forward backtest's equity goes negative and
later trades flip the sign back, so the report printed a result from an
impossible ledger. The sum is checked on the resolved values, so a flag combined
with a setting is refused too. run_phase0_report is replaced by a recorder, so
nothing is read from disk.
"""

from __future__ import annotations

import pytest

from app.cli import regime as cli
from app.config import Settings

MESSAGE = "regime-cli: error: fee and slippage together must be below 100 percent"


@pytest.fixture
def report_calls(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    monkeypatch.setattr(cli, "run_phase0_report", recorder)
    return calls


def _use_settings(monkeypatch, **overrides) -> None:
    # model_construct: the code defaults plus the overrides, with no validation
    # and no environment, so the CLI's own check is what is exercised.
    settings = Settings.model_construct(**overrides)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


@pytest.mark.parametrize(("fee", "slippage"), [("60", "60"), ("50", "50")],
                         ids=["above-100", "exactly-100"])
def test_two_flags_that_together_reach_100_percent_are_a_usage_error(
        monkeypatch, report_calls, capsys, fee, slippage):
    _use_settings(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--fee-pct", fee, "--slippage-pct", slippage])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert MESSAGE in captured.err
    assert captured.out == ""
    assert report_calls == []           # the report was never attempted


def test_a_flag_is_summed_with_the_setting_it_does_not_override(monkeypatch, report_calls, capsys):
    _use_settings(monkeypatch, slippage_pct=50.0)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--fee-pct", "50"])
    assert exc.value.code == 2
    assert MESSAGE in capsys.readouterr().err
    assert report_calls == []


def test_two_settings_that_together_reach_100_percent_are_refused(monkeypatch, report_calls, capsys):
    _use_settings(monkeypatch, fee_pct=60.0, slippage_pct=60.0)
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
    assert MESSAGE in capsys.readouterr().err
    assert report_calls == []


def test_a_sum_just_below_100_percent_still_reaches_the_report(monkeypatch, report_calls):
    _use_settings(monkeypatch)
    cli.main(["--fee-pct", "99.9", "--slippage-pct", "0"])
    [kwargs] = report_calls
    assert (kwargs["fee_pct"], kwargs["slippage_pct"]) == (99.9, 0.0)


def test_the_default_costs_are_forwarded_unchanged(monkeypatch, report_calls):
    _use_settings(monkeypatch)
    cli.main([])
    [kwargs] = report_calls
    assert (kwargs["fee_pct"], kwargs["slippage_pct"]) == (0.3, 0.5)
