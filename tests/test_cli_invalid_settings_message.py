"""An invalid setting in the environment is one line and exit 2 in every app CLI.

Settings refuses impossible values when it loads, but evaluate-cli, regime-cli
and compare-cli did not catch the error, so a typo such as STARTING_CASH=0
ended in a pydantic traceback that also printed the rejected value. The loaders
and the database are replaced by functions that fail the test if reached.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.cli import compare, evaluate, regime
from app.config import Settings, get_settings, settings_error_text

CLIS = [(evaluate, []), (regime, []), (compare, ["1"])]
CLI_IDS = ["evaluate-cli", "regime-cli", "compare-cli"]


@pytest.fixture(autouse=True)
def nothing_is_loaded(monkeypatch):
    def reached(*args, **kwargs):
        raise AssertionError("the CLI went on with an invalid environment")

    for module, name in [(evaluate, "load_or_fetch"), (evaluate, "evaluate"),
                         (regime, "run_phase0_report"),
                         (compare, "init_db"), (compare, "get_session_factory")]:
        monkeypatch.setattr(module, name, reached)


@pytest.mark.parametrize(("cli", "argv"), CLIS, ids=CLI_IDS)
def test_an_invalid_setting_is_one_line_naming_the_variable(monkeypatch, capsys, cli, argv):
    monkeypatch.setenv("STARTING_CASH", "0")
    get_settings.cache_clear()
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    last_line = captured.err.splitlines()[-1]
    assert last_line.endswith(
        "invalid setting in the environment: STARTING_CASH: Input should be greater than 0")
    assert "Traceback" not in captured.err
    assert "input_value" not in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(("cli", "argv"), CLIS, ids=CLI_IDS)
def test_every_refused_variable_is_named_and_no_value_is_printed(monkeypatch, capsys, cli, argv):
    monkeypatch.setenv("FEE_PCT", "-5.4321")
    monkeypatch.setenv("AGENT_MAX_CALLS", "not-a-number")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-key")
    get_settings.cache_clear()
    with pytest.raises(SystemExit) as exc:
        cli.main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "FEE_PCT: " in err and "AGENT_MAX_CALLS: " in err
    for value in ("5.4321", "not-a-number", "placeholder-key"):
        assert value not in err


def test_settings_error_text_joins_the_entries_on_one_line():
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, starting_cash=0, agent_max_calls=-1)
    assert settings_error_text(excinfo.value) == (
        "STARTING_CASH: Input should be greater than 0; "
        "AGENT_MAX_CALLS: Input should be greater than or equal to 0")
