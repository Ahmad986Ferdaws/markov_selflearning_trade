"""Argument handling for evaluate-cli and kalman-cli.

The hand-rolled argv scan silently ignored a bare `--provider`, took the NEXT
FLAG as the provider name (`--provider --cache-only` ran a full evaluation
with "unknown llm_provider='--cache-only'" and wrote a record, exit 0), ran a
~40 s evaluation on `--help` or any typo, and let a `.env` grid typo surface
as a traceback after the data load. kalman-cli's `--help` exited 1.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from kalman import cli as kalman_cli


@pytest.fixture
def no_data(monkeypatch):
    """Fail loudly if the CLI reaches the data layer."""
    reached = []

    def boom(*a, **k):
        reached.append(a)
        raise AssertionError("load_or_fetch must not be reached for a bad invocation")
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", boom)
    yield
    # main() reports a failed load as exit 2, so the raise alone no longer fails a test
    assert not reached, "load_or_fetch must not be reached for a bad invocation"


@pytest.mark.parametrize("argv", [
    ["--provider"],                 # missing value used to be silently ignored
    ["--provider", "--cache-only"], # next flag used to become the provider name
    ["--provider", "bogus"],
    ["--years", "0"],
    ["--years", "three"],
    ["--not-a-flag"],
    ["--ref"],                      # abbreviation would have meant --refresh: a live fetch
    ["--prov", "none"],
    ["--sym", "BTC-USD"],
])
def test_evaluate_bad_invocations_exit_2_before_touching_data(argv, no_data, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(argv)
    assert exc.value.code == 2
    assert "Traceback" not in capsys.readouterr().err


def test_evaluate_help_exits_0_with_usage(no_data, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: evaluate-cli" in out and "--cache-only" in out and "--symbol" in out


def test_evaluate_env_grid_typo_is_one_line_not_a_traceback(no_data, monkeypatch, capsys):
    monkeypatch.setattr(evaluate_cli, "get_settings",
                        lambda: Settings(_env_file=None, eval_grid_windows="10,abc"))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main([])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("evaluate-cli: invalid EVAL_GRID_WINDOWS") and "abc" in err


def test_evaluate_engine_value_error_is_one_line(monkeypatch, capsys):
    import pandas as pd
    tiny = pd.DataFrame({"Close": [1.0, 1.1, 1.2]},
                        index=pd.date_range("2020-01-01", periods=3, freq="D"))
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", lambda *a, **k: (tiny, "cache:tiny"))
    monkeypatch.setattr(evaluate_cli, "get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--provider", "none"])
    assert exc.value.code == 2
    assert "Not enough history" in capsys.readouterr().err


def test_evaluate_refresh_of_an_unknown_ticker_is_one_line_not_a_traceback(monkeypatch, capsys):
    # what fetch_daily_history raises under --refresh for a ticker Yahoo does not know
    def no_data_returned(*a, **k):
        raise ValueError("No data returned for NOPE")
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", no_data_returned)
    monkeypatch.setattr(evaluate_cli, "get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", "NOPE", "--refresh", "--provider", "none"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == "evaluate-cli: could not load NOPE (3y): No data returned for NOPE\n"
    assert captured.out == ""


def test_evaluate_unreadable_pinned_snapshot_is_one_line_not_a_traceback(monkeypatch, capsys):
    # a truncated pickle makes pd.read_pickle raise something that is not a ValueError
    import pickle

    def truncated(*a, **k):
        raise pickle.UnpicklingError("pickle data was truncated")
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", truncated)
    monkeypatch.setattr(evaluate_cli, "get_settings", lambda: Settings(_env_file=None))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", "BTC-USD", "--provider", "none"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith("evaluate-cli: could not load BTC-USD (3y): ")
    assert "pickle data was truncated" in captured.err and captured.err.count("\n") == 1
    assert captured.out == ""


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


def test_evaluate_symbol_flag_runs_the_pinned_snapshot(monkeypatch, tmp_path, capsys):
    # end-to-end on the committed BTC snapshot; the record goes to tmp, not results/
    from app.services.data_cache import save_run_record

    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    monkeypatch.setattr(evaluate_cli, "save_run_record", lambda report: save_run_record(report, tmp_path))
    evaluate_cli.main(["--symbol", "BTC-USD", "--years", "3", "--provider", "none"])
    out = capsys.readouterr().out
    assert "cache:data/snapshots/BTC-USD_3y.pkl" in out
    assert "Model        hit-rate: 90.9%" in out          # the CI determinism grep
    assert "Persistence  hit-rate: 90.9%" in out
    assert list(tmp_path.glob("BTC-USD_*.json"))


@pytest.mark.parametrize("argv", [["--years", "5"], ["--symbol", "NOPE-USD"], ["--symbol", "BTC-USD", "--years", "7"]])
def test_unpinned_symbol_or_span_is_refused_without_refresh(argv, monkeypatch, capsys):
    # the only way to the network is --refresh; a new (symbol, years) pair must
    # not fetch just because the flags were spelled correctly
    def boom(*a, **k):
        raise AssertionError("fetch_daily_history must not be reached")
    monkeypatch.setattr("app.services.data_cache.fetch_daily_history", boom)
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(argv + ["--provider", "none"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "no pinned snapshot" in err and "--refresh" in err


def test_symbol_is_upper_cased_and_empty_is_refused(monkeypatch, capsys, tmp_path):
    from app.services.data_cache import save_run_record

    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol=", "--provider", "none"])
    assert exc.value.code == 2 and "must not be empty" in capsys.readouterr().err
    monkeypatch.setattr(evaluate_cli, "save_run_record", lambda report: save_run_record(report, tmp_path))
    evaluate_cli.main(["--symbol", "btc-usd", "--provider", "none"])
    assert "cache:data/snapshots/BTC-USD_3y.pkl" in capsys.readouterr().out


def test_provider_choice_is_case_insensitive_like_the_env_setting(no_data, capsys):
    # the .env value is lower-cased by make_provider; the flag must match
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--provider", "Ollama", "--symbol", "NOPE"])
    assert exc.value.code == 2 and "no pinned snapshot" in capsys.readouterr().err   # got past parsing


@pytest.mark.parametrize(("argv", "env_provider"), [
    (["--cache-only"], "none"),                       # LLM_PROVIDER unset: the default
    (["--provider", "none", "--cache-only"], "ollama"),   # the flag outranks LLM_PROVIDER
    (["--cache-only"], " None "),                     # normalised like make_provider does
])
def test_cache_only_without_a_provider_is_refused_before_touching_data(
        argv, env_provider, no_data, monkeypatch, capsys):
    # it used to run the plain baseline evaluation and exit 0: a record with no
    # agent row for a user who asked to replay the agent
    monkeypatch.setattr(evaluate_cli, "get_settings",
                        lambda: Settings(_env_file=None, regime_symbol="BTC-USD",
                                         llm_provider=env_provider))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(argv)
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == ("evaluate-cli: --cache-only replays the agent and needs a provider "
                            "(--provider or LLM_PROVIDER)\n")
    assert captured.out == ""


def test_cache_only_with_a_provider_gets_past_the_provider_check(no_data, capsys):
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--provider", "ollama", "--cache-only", "--symbol", "NOPE"])
    assert exc.value.code == 2 and "no pinned snapshot" in capsys.readouterr().err


def test_agent_cache_only_setting_alone_does_not_need_a_provider(monkeypatch, capsys):
    # AGENT_CACHE_ONLY is a standing safety switch, not a request to replay the
    # agent: without the flag the baseline run must still go ahead
    import pandas as pd
    tiny = pd.DataFrame({"Close": [1.0, 1.1, 1.2]},
                        index=pd.date_range("2020-01-01", periods=3, freq="D"))
    monkeypatch.setattr(evaluate_cli, "load_or_fetch", lambda *a, **k: (tiny, "cache:tiny"))
    monkeypatch.setattr(evaluate_cli, "get_settings",
                        lambda: Settings(_env_file=None, regime_symbol="BTC-USD",
                                         llm_provider="none", agent_cache_only=True))
    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main([])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "Not enough history" in captured.err      # it reached the engine
    assert "--cache-only" not in captured.err


# --- kalman-cli -----------------------------------------------------------------
def test_kalman_help_exits_0(capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["--help"])
    assert exc.value.code == 0
    assert "usage: kalman-cli" in capsys.readouterr().out


def test_kalman_unknown_command_exits_2(capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["bogus"])
    assert exc.value.code == 2


def test_kalman_default_is_demo(monkeypatch):
    calls = []
    monkeypatch.setitem(kalman_cli.COMMANDS, "demo", lambda: calls.append("demo"))
    kalman_cli.main([])
    assert calls == ["demo"]


def test_kalman_pair_symbols_reach_the_command(monkeypatch):
    calls = []
    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", lambda *s: calls.append(s))
    kalman_cli.main(["pairs", "AAPL", "MSFT"])
    kalman_cli.main(["pairs"])
    assert calls == [("AAPL", "MSFT"), ()]


@pytest.mark.parametrize("argv", [
    ["demo", "AAPL"], ["pairs", "A", "B", "C"],
    ["pairs", "QQQ"],            # used to run QQQ against the default second leg, QQQ
    ["walkforward", "SPY"],
    ["pairs", "SPY", "spy"],     # a self-pair, whatever the spelling
])
def test_kalman_symbol_arity_is_checked(argv, monkeypatch):
    monkeypatch.setitem(kalman_cli.COMMANDS, "demo", lambda: None)
    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", lambda *s: None)
    monkeypatch.setitem(kalman_cli.COMMANDS, "walkforward", lambda *s: None)
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(argv)
    assert exc.value.code == 2


def test_kalman_one_symbol_and_self_pair_errors_say_what_is_wrong(monkeypatch, capsys):
    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", lambda *s: None)
    with pytest.raises(SystemExit):
        kalman_cli.main(["pairs", "QQQ"])
    assert "`pairs` takes zero or two symbols, got ['QQQ']" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        kalman_cli.main(["pairs", "SPY", "spy"])
    assert "two different symbols" in capsys.readouterr().err


def test_kalman_unpinned_pair_is_a_usage_error_not_a_traceback(capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "SPY", "NOPE"])
    assert exc.value.code == 2
    assert "no pinned snapshot" in capsys.readouterr().err
