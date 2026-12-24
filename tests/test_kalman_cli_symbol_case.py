"""kalman-cli upper-cases its pair symbols, as evaluate-cli and regime-cli do.

The symbols were passed through as typed and became part of the snapshot file
name. `kalman-cli pairs spy qqq` therefore found SPY_20y.pkl on a
case-insensitive volume (and labelled its report 'spy/qqq') but was 'no pinned
snapshot for that pair' on Linux. Every pinned file is upper-case.
"""

from __future__ import annotations

import pytest

from kalman import cli as kalman_cli


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def recorder(command):
        def record(*symbols, **kwargs):
            calls.append((command, symbols))
        return record

    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", recorder("pairs"))
    monkeypatch.setitem(kalman_cli.COMMANDS, "walkforward", recorder("walkforward"))
    return calls


def test_lower_case_symbols_reach_pairs_upper_cased(recorded):
    kalman_cli.main(["pairs", "spy", "qqq"])
    assert recorded == [("pairs", ("SPY", "QQQ"))]


def test_punctuated_symbols_reach_walkforward_upper_cased(recorded):
    kalman_cli.main(["walkforward", "btc-usd", "eurusd=x"])
    assert recorded == [("walkforward", ("BTC-USD", "EURUSD=X"))]


def test_upper_case_symbols_are_passed_through_unchanged(recorded):
    kalman_cli.main(["pairs", "SPY", "QQQ"])
    assert recorded == [("pairs", ("SPY", "QQQ"))]


def test_no_symbols_still_means_the_command_defaults(recorded):
    kalman_cli.main(["pairs"])
    assert recorded == [("pairs", ())]


def test_the_same_symbol_in_two_cases_is_still_refused(recorded, capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "spy", "SPY"])
    assert exc.value.code == 2
    assert "`pairs` needs two different symbols" in capsys.readouterr().err
    assert recorded == []


def test_an_invalid_symbol_is_still_refused_as_typed(recorded, capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "../spy", "qqq"])
    assert exc.value.code == 2
    assert "not a valid symbol: '../spy'" in capsys.readouterr().err
    assert recorded == []
