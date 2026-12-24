"""evaluate-cli --cache-only with the anthropic provider and no API key is refused.

make_provider returns None for anthropic with an empty key, so _build_policies
added no agent and a run that asked to replay the agent exited 0 with a plain
baseline record. The flag is now refused before any data is loaded. The data
layer and the record writer are stubs here: nothing is fetched or written.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings

ARGV = ["--symbol", "X", "--provider", "anthropic", "--cache-only"]


class ReachedThePolicyBuilder(Exception):
    pass


@pytest.fixture
def stubbed_io(monkeypatch, tmp_path):
    """Stub the data layer and the record writer; return the calls each received."""
    calls: dict[str, list] = {"load_or_fetch": [], "save_run_record": []}
    tiny = pd.DataFrame({"Close": [1.0, 1.1, 1.2]},
                        index=pd.date_range("2020-01-01", periods=3, freq="D"))

    def fake_load_or_fetch(*args, **kwargs):
        calls["load_or_fetch"].append((args, kwargs))
        return tiny, "cache:tiny"

    def fake_save_run_record(*args, **kwargs):
        calls["save_run_record"].append((args, kwargs))
        return tmp_path / "never-written.json"

    monkeypatch.setattr(evaluate_cli, "load_or_fetch", fake_load_or_fetch)
    monkeypatch.setattr(evaluate_cli, "snapshot_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(evaluate_cli, "save_run_record", fake_save_run_record)
    return calls


def _settings(monkeypatch, **overrides) -> None:
    monkeypatch.setattr(evaluate_cli, "get_settings",
                        lambda: Settings(_env_file=None, regime_symbol="BTC-USD", **overrides))


def test_cache_only_with_anthropic_and_no_key_is_refused_before_touching_data(
        stubbed_io, monkeypatch, capsys):
    _settings(monkeypatch, anthropic_api_key="")

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(ARGV)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == ("evaluate-cli: --cache-only with the anthropic provider needs "
                            "ANTHROPIC_API_KEY set (it is not used: a replay makes no call)\n")
    assert captured.out == ""
    assert stubbed_io == {"load_or_fetch": [], "save_run_record": []}


def test_the_refusal_comes_before_a_refresh_can_fetch(stubbed_io, monkeypatch, capsys):
    _settings(monkeypatch, anthropic_api_key="")

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main([*ARGV, "--refresh"])

    assert exc.value.code == 2
    assert "needs ANTHROPIC_API_KEY" in capsys.readouterr().err
    assert stubbed_io["load_or_fetch"] == []


def test_cache_only_with_anthropic_and_a_key_reaches_the_policy_builder(
        stubbed_io, monkeypatch, capsys):
    _settings(monkeypatch, anthropic_api_key="k")
    seen: list[tuple[str, bool]] = []

    def recording_build_policies(settings, cache_only=False, **kwargs):
        seen.append((settings.llm_provider, cache_only))
        raise ReachedThePolicyBuilder

    monkeypatch.setattr(evaluate_cli, "_build_policies", recording_build_policies)

    with pytest.raises(ReachedThePolicyBuilder):
        evaluate_cli.main(ARGV)

    assert seen == [("anthropic", True)]
    assert len(stubbed_io["load_or_fetch"]) == 1
    assert stubbed_io["save_run_record"] == []
    assert "ANTHROPIC_API_KEY" not in capsys.readouterr().err


def test_agent_cache_only_setting_alone_still_runs_the_baseline_without_a_key(
        stubbed_io, monkeypatch, capsys):
    # AGENT_CACHE_ONLY is a standing safety switch, not a request to replay the
    # agent: without the flag the keyless anthropic run stays a baseline run
    _settings(monkeypatch, llm_provider="anthropic", anthropic_api_key="", agent_cache_only=True)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(["--symbol", "X"])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "Not enough history" in captured.err      # it reached the engine
    assert "ANTHROPIC_API_KEY" not in captured.err
    assert len(stubbed_io["load_or_fetch"]) == 1
