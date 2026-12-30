"""evaluate-cli names the flag when --symbol is blank.

main (app/cli/evaluate.py) stops a blank --symbol with "--symbol must not be
empty". Without that check the value falls through to the settings check one
step on and is refused as "REGIME_SYMBOL must not be empty": the same exit 2,
blaming a variable the user did not set. The one existing assertion
(tests/test_cli_args.py) looks for "must not be empty", which both messages
satisfy, so here the whole stderr line is pinned.

Offline: get_settings returns code defaults with no provider, and
load_or_fetch is a stub, so nothing is loaded, fetched or written.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings


def _settings() -> Settings:
    return Settings(_env_file=None, regime_symbol="BTC-USD", llm_provider="none")


@pytest.mark.parametrize("argv", [["--symbol", ""], ["--symbol=   "], ["--symbol", "\t"]],
                         ids=["empty", "spaces", "tab"])
def test_a_blank_symbol_flag_is_refused_by_name_before_anything_is_loaded(
        monkeypatch, capsys, argv):
    def never_called(*args, **kwargs):
        pytest.fail("load_or_fetch was reached with a blank --symbol")

    monkeypatch.setattr(evaluate_cli, "get_settings", _settings)
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", never_called)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(argv)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == "evaluate-cli: --symbol must not be empty\n"
    assert captured.out == ""


def test_a_padded_lower_case_symbol_is_not_refused_as_blank(monkeypatch, capsys, tmp_path):
    asked: list[str] = []

    def stub_loader(symbol, **kwargs):
        asked.append(symbol)
        raise RuntimeError("stub loader")       # stop main right after the symbol checks

    pinned = tmp_path / "pinned.pkl"
    pinned.write_bytes(b"")
    monkeypatch.setattr(evaluate_cli, "get_settings", _settings)
    monkeypatch.setattr(evaluate_cli, "snapshot_path", lambda symbol, years, **kwargs: pinned)
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", stub_loader)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", " btc-usd "])

    assert exc.value.code == 2
    assert asked == ["BTC-USD"]
    captured = capsys.readouterr()
    assert captured.err == "evaluate-cli: could not load BTC-USD (3y): stub loader\n"
    assert captured.out == ""
