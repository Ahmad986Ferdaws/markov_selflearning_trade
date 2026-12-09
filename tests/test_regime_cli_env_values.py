"""regime-cli range-checks the window, k and costs it takes from .env, not only
its flags. A bad REGIME_WINDOW / REGIME_K / FEE_PCT / SLIPPAGE_PCT used to reach
the report unchecked: NaN labelled every day sideways without a word, a window
of 1 made every label missing and the report blamed the history instead.
run_phase0_report is replaced by a recorder, so nothing is read from disk."""

from __future__ import annotations

import pytest

from app.cli import regime as cli
from app.config import Settings


@pytest.fixture
def report_calls(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    monkeypatch.setattr(cli, "run_phase0_report", recorder)
    return calls


def _use_settings(monkeypatch, **overrides) -> None:
    # model_construct: the code defaults plus the overrides, nothing else. It
    # reads neither the process environment nor a .env file, so an exported
    # REGIME_WINDOW cannot leak into a case, and it skips validation, so a bad
    # value reaches regime-cli's own check even where Settings would refuse it.
    settings = Settings.model_construct(**overrides)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


@pytest.mark.parametrize(("overrides", "variable"), [
    ({"regime_window": 1}, "REGIME_WINDOW"),
    ({"regime_k": float("nan")}, "REGIME_K"),
    ({"fee_pct": -5.0}, "FEE_PCT"),
    ({"slippage_pct": float("inf")}, "SLIPPAGE_PCT"),
])
def test_a_bad_value_from_the_environment_is_a_usage_error_naming_the_variable(
        monkeypatch, report_calls, capsys, overrides, variable):
    _use_settings(monkeypatch, **overrides)
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert f"regime-cli: error: {variable} must be" in captured.err
    assert captured.out == ""
    assert report_calls == []           # the report was never attempted


def test_a_valid_flag_replaces_the_bad_environment_value_it_overrides(monkeypatch, report_calls):
    _use_settings(monkeypatch, regime_window=1, regime_k=float("nan"), fee_pct=-5.0)
    cli.main(["--window", "30", "--k", "0.2", "--fee-pct", "0.3"])
    [kwargs] = report_calls
    assert (kwargs["window"], kwargs["k"], kwargs["fee_pct"]) == (30, 0.2, 0.3)


def test_a_bad_flag_keeps_its_own_message_even_when_the_environment_is_bad_too(
        monkeypatch, report_calls, capsys):
    _use_settings(monkeypatch, regime_window=1)
    with pytest.raises(SystemExit) as exc:
        cli.main(["--window", "1"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--window must be at least 2 (a rolling mean needs two bars)" in err
    assert "REGIME_WINDOW" not in err
    assert report_calls == []


def test_default_settings_pass_the_checks_and_reach_the_report_unchanged(monkeypatch, report_calls):
    # exported values must not reach these cases: the helper ignores the environment
    monkeypatch.setenv("REGIME_WINDOW", "1")
    monkeypatch.setenv("REGIME_K", "0.9")
    monkeypatch.setenv("SLIPPAGE_PCT", "7")
    _use_settings(monkeypatch)
    cli.main([])
    [kwargs] = report_calls
    assert (kwargs["window"], kwargs["k"]) == (20, 0.5)
    assert (kwargs["fee_pct"], kwargs["slippage_pct"]) == (0.3, 0.5)


def test_inclusive_edge_flags_window_2_k_0_and_a_99_9_percent_fee_reach_the_report(
        monkeypatch, report_calls):
    _use_settings(monkeypatch)
    cli.main(["--window", "2", "--k", "0", "--fee-pct", "99.9", "--slippage-pct", "0"])
    [kwargs] = report_calls
    assert (kwargs["window"], kwargs["k"]) == (2, 0.0)
    assert (kwargs["fee_pct"], kwargs["slippage_pct"]) == (99.9, 0.0)


def test_inclusive_edge_environment_window_2_and_k_0_reach_the_report(monkeypatch, report_calls):
    _use_settings(monkeypatch, regime_window=2, regime_k=0.0)
    cli.main([])
    [kwargs] = report_calls
    assert (kwargs["window"], kwargs["k"]) == (2, 0.0)
