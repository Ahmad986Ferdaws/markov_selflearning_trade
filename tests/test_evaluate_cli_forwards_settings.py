"""evaluate-cli forwards --refresh, --years and the .env costs and controls it was given.

Every other CLI test runs with the default values, so a main() that ignored
FEE_PCT, SLIPPAGE_PCT or EVAL_TRAIN_FRAC from .env, never passed --refresh on, or
accepted --years 0 would still pass the suite. Here the settings differ from
every default, and load_or_fetch and evaluate are replaced by recorders, so
nothing is read from disk, fetched or evaluated.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings


def _settings() -> Settings:
    # none of these is the code default (0.3, 0.5, 0.7, "10,20,30", "0.2,0.35,0.5,0.75")
    return Settings(_env_file=None, fee_pct=0.1, slippage_pct=0.2, eval_train_frac=0.6,
                    eval_grid_windows="10", eval_grid_k="0.5", llm_provider="none")


@pytest.fixture
def recorded(monkeypatch):
    calls: dict[str, list] = {"load_or_fetch": [], "evaluate": []}
    frame = pd.DataFrame({"Close": [100.0, 101.0, 102.0]},
                         index=pd.date_range("2024-01-01", periods=3, freq="D"))

    def load_recorder(*args, **kwargs):
        calls["load_or_fetch"].append((args, kwargs))
        return frame, "recorded"

    def evaluate_recorder(*args, **kwargs):
        calls["evaluate"].append((args, kwargs))
        raise ValueError("stop")        # ends the run through the CLI's own exit-2 route

    monkeypatch.setattr(evaluate_cli, "get_settings", _settings)
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", load_recorder)
    monkeypatch.setattr(evaluate_cli, "evaluate", evaluate_recorder)
    calls["frame"] = frame
    return calls


def test_refresh_years_costs_and_controls_reach_the_loader_and_the_engine(recorded, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", "NEW", "--refresh"])
    assert exc.value.code == 2
    assert capsys.readouterr().err == "evaluate-cli: stop\n"

    [(load_args, load_kwargs)] = recorded["load_or_fetch"]
    assert load_args == ("NEW",)
    assert load_kwargs == {"years": 3, "refresh": True}

    [(evaluate_args, evaluate_kwargs)] = recorded["evaluate"]
    assert evaluate_args[0] is recorded["frame"]
    assert evaluate_kwargs["symbol"] == "NEW"
    assert evaluate_kwargs["fee_pct"] == 0.1
    assert evaluate_kwargs["slippage_pct"] == 0.2
    assert evaluate_kwargs["train_frac"] == 0.6
    assert evaluate_kwargs["grid_windows"] == (10,)
    assert evaluate_kwargs["grid_k"] == (0.5,)


def test_without_the_flag_the_loader_is_told_not_to_refresh(recorded, monkeypatch, tmp_path):
    # any existing path satisfies the pinned-snapshot check; the loader is a recorder
    monkeypatch.setattr(evaluate_cli, "snapshot_path", lambda symbol, years: tmp_path)
    with pytest.raises(SystemExit):
        evaluate_cli.main(["--symbol", "NEW", "--years", "7"])
    [(load_args, load_kwargs)] = recorded["load_or_fetch"]
    assert load_args == ("NEW",)
    assert load_kwargs == {"years": 7, "refresh": False}


def test_years_zero_is_refused_before_any_data_is_loaded(recorded, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--years", "0"])
    assert exc.value.code == 2
    assert "--years must be a positive integer" in capsys.readouterr().err
    assert recorded["load_or_fetch"] == []
    assert recorded["evaluate"] == []
