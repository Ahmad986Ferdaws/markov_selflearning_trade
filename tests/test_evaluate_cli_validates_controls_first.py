"""evaluate-cli refuses out-of-range evaluation settings before any data or provider work.

app/cli/evaluate.py promised to "validate the grid before touching data or a
provider", but only the int/float parse ran there: EVAL_TRAIN_FRAC=1.5 or a
grid window below 2 was refused by evaluate() itself, after load_or_fetch (a
live fetch and re-pin under --refresh) and _build_policies (a provider health
ping). The range checks now run right after the parse, and the message names
the environment variables the user must fix.

Offline: get_settings, load_or_fetch and _build_policies are replaced; the two
recorders prove neither was reached.
"""

from __future__ import annotations

import math

import pytest

from app.cli import evaluate as cli
from app.config import Settings


def _run_refused(monkeypatch, capsys, **overrides) -> str:
    calls: list[tuple] = []

    def load_recorder(*args, **kwargs):
        calls.append(("load_or_fetch", args, kwargs))
        raise AssertionError("load_or_fetch must not be reached")

    def policies_recorder(*args, **kwargs):
        calls.append(("_build_policies", args, kwargs))
        raise AssertionError("_build_policies must not be reached")

    settings = Settings(_env_file=None, llm_provider="none", **overrides)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "load_or_fetch", load_recorder)
    monkeypatch.setattr(cli, "_build_policies", policies_recorder)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--refresh"])

    assert excinfo.value.code == 2
    assert calls == []
    return capsys.readouterr().err


@pytest.mark.parametrize("train_frac", [1.5, math.nan, 0.0])
def test_a_bad_eval_train_frac_is_refused_before_any_load_or_provider(
        monkeypatch, capsys, train_frac):
    err = _run_refused(monkeypatch, capsys, eval_train_frac=train_frac)

    assert "EVAL_TRAIN_FRAC" in err
    assert "train_frac must be finite" in err


def test_a_grid_window_below_two_is_refused_before_any_load_or_provider(monkeypatch, capsys):
    err = _run_refused(monkeypatch, capsys, eval_grid_windows="1")

    assert "EVAL_GRID_WINDOWS" in err
    assert "grid_windows must contain integers >= 2" in err
