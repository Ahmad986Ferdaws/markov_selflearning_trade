"""evaluate-cli normalises REGIME_SYMBOL the way it already normalises --symbol.

Only the flag was stripped and upper-cased. REGIME_SYMBOL=btc-usd on a
case-insensitive filesystem evaluated the BTC-USD snapshot but saved a second
record family "btc-usd_..."; a padded value was refused as unpinned with the
spaces in the message; a blank one named a snapshot "_3y.pkl". The run is the
committed BTC snapshot and the record is written under tmp_path, never results/.
The assertions are on the report and the record's name, not on whether a
lower-case path exists, so they hold on either kind of filesystem.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.data_cache import save_run_record


def _use_symbol(monkeypatch, regime_symbol: str) -> None:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    settings = Settings(_env_file=None, regime_symbol=regime_symbol, eval_train_frac=0.7,
                        eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                        fee_pct=0.3, slippage_pct=0.5, llm_provider="none")
    monkeypatch.setattr(evaluate_cli, "get_settings", lambda: settings)


def test_a_lower_case_padded_settings_symbol_evaluates_the_pinned_snapshot(
        monkeypatch, tmp_path, capsys):
    reports = []

    def save_under_tmp(report):
        reports.append(report)
        return save_run_record(report, tmp_path)

    _use_symbol(monkeypatch, " btc-usd ")
    monkeypatch.setattr(evaluate_cli, "save_run_record", save_under_tmp)

    evaluate_cli.main(["--provider", "none"])

    out = capsys.readouterr().out
    assert "cache:data/snapshots/BTC-USD_3y.pkl" in out
    assert "=== Daily Evaluation: BTC-USD ===" in out
    [report] = reports
    assert report.symbol == "BTC-USD"
    [record] = list(tmp_path.glob("*.json"))
    assert record.name.startswith("BTC-USD_")


@pytest.mark.parametrize("value", ["   ", ""], ids=["spaces", "empty"])
def test_a_blank_settings_symbol_is_refused_naming_the_variable(monkeypatch, capsys, value):
    def reached(*args, **kwargs):
        raise AssertionError("no data may be loaded for a blank symbol")

    _use_symbol(monkeypatch, value)
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", reached)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--provider", "none"])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == "evaluate-cli: REGIME_SYMBOL must not be empty\n"
    assert captured.out == ""
