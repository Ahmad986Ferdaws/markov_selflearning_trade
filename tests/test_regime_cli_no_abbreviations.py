"""regime-cli refuses abbreviated flags.

The parser is built with allow_abbrev=False, but nothing pinned it (evaluate-cli's
is pinned in tests/test_cli_args.py). With abbreviations on, `--sym ETH-USD`
would quietly mean --symbol and `--fee 0.1` would mean --fee-pct: a report on a
symbol, or at a cost, given through a flag the help text does not list.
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
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))
    return recorded


@pytest.mark.parametrize("argv", [
    ["--win", "30"], ["--sym", "SPY"], ["--year", "20"], ["--fee", "0.1"], ["--slip", "0.1"],
], ids=["window", "symbol", "years", "fee-pct", "slippage-pct"])
def test_an_abbreviated_flag_is_a_usage_error_and_no_report_is_attempted(calls, capsys, argv):
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert f"unrecognized arguments: {' '.join(argv)}" in captured.err
    assert captured.out == ""
    assert calls == []


def test_the_full_spellings_reach_the_report(calls):
    cli.main(["--window", "30", "--symbol", "SPY", "--years", "20",
              "--fee-pct", "0.1", "--slippage-pct", "0.1"])

    [kwargs] = calls
    assert kwargs["window"] == 30
    assert kwargs["symbol"] == "SPY"
    assert kwargs["years"] == 20
    assert kwargs["fee_pct"] == pytest.approx(0.1)
    assert kwargs["slippage_pct"] == pytest.approx(0.1)
