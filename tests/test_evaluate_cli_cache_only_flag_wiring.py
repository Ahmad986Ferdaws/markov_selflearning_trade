"""evaluate-cli hands its --cache-only flag to the policy builder.

`_build_policies(s, cache_only=args.cache_only)` is the one line that turns the
flag's promise ("never make a live call") into behaviour. Existing tests call
_build_policies directly or stop before that line, so dropping the argument
passed the whole suite while `--provider anthropic --cache-only` would have
made live, billable requests. Here the data layer is a stub and _build_policies
is a recorder that stops the run: no provider is built, nothing is written.
"""

from __future__ import annotations

import pandas as pd
import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings


class StopAtThePolicyBuilder(Exception):
    pass


@pytest.mark.parametrize(("argv", "expected"), [
    (["--provider", "ollama", "--cache-only"], [("ollama", True)]),
    (["--provider", "ollama"], [("ollama", False)]),
])
def test_the_cache_only_flag_reaches_the_policy_builder(argv, expected, monkeypatch, tmp_path):
    tiny = pd.DataFrame({"Close": [1.0, 1.1, 1.2]},
                        index=pd.date_range("2020-01-01", periods=3, freq="D"))
    recorded: list[tuple[str, bool]] = []

    def recording_build_policies(settings, cache_only=False, **kwargs):
        recorded.append((settings.llm_provider, cache_only))
        raise StopAtThePolicyBuilder

    monkeypatch.setattr(evaluate_cli, "load_or_fetch", lambda *args, **kwargs: (tiny, "cache:tiny"))
    monkeypatch.setattr(evaluate_cli, "snapshot_path", lambda *args, **kwargs: tmp_path)
    monkeypatch.setattr(evaluate_cli, "get_settings",
                        lambda: Settings(_env_file=None, regime_symbol="BTC-USD", llm_provider="none"))
    monkeypatch.setattr(evaluate_cli, "_build_policies", recording_build_policies)

    with pytest.raises(StopAtThePolicyBuilder):
        evaluate_cli.main(argv)

    assert recorded == expected
    assert list(tmp_path.iterdir()) == []
