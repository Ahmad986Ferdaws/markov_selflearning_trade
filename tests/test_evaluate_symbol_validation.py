"""evaluate() (app/services/evaluation.py) refuses a symbol that is not a non-empty string.

Every control and the policies mapping were validated up front, but `symbol`
was not: evaluate(history, symbol=123) returned DailyReport(symbol=123), and
the failure only surfaced in save_run_record (a bare TypeError from re.sub)
after the whole evaluation, and any billed agent calls, had already run. A
blank symbol was silently stored under the placeholder name 'symbol_<sha>.json'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

GRID = dict(grid_windows=(10,), grid_k=(0.5,))      # one config: fast, deterministic


def _trending_history(periods: int = 400, seed: int = 0) -> pd.DataFrame:
    """Alternating up/down regimes (drift >~ vol), as in tests/test_evaluation.py."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=periods, freq="D")
    drift = np.where((np.arange(periods) // 50) % 2 == 0, 0.015, -0.015)
    rets = drift + rng.normal(0, 0.012, periods)
    return pd.DataFrame({"Close": 100 * np.cumprod(1 + rets)}, index=idx)


def _recording_policy(calls: list):
    def policy(ctx):
        calls.append(ctx.day_index)
        return 1.0
    return policy


@pytest.mark.parametrize("symbol", [123, None, "", "   "], ids=["int", "none", "empty", "blank"])
def test_a_bad_symbol_is_refused_before_any_policy_runs(symbol):
    calls: list = []
    with pytest.raises(ValueError, match="symbol must be a non-empty string"):
        evaluate(_trending_history(), symbol=symbol, policies={"probe": _recording_policy(calls)}, **GRID)
    assert calls == []


@pytest.mark.parametrize("symbol", [123, ""], ids=["int", "empty"])
def test_a_bad_symbol_is_refused_before_the_history_is_looked_at(symbol):
    # a history evaluate() would refuse on its own: the symbol is checked first
    with pytest.raises(ValueError, match="symbol must be a non-empty string"):
        evaluate(_trending_history(periods=20), symbol=symbol, **GRID)
    with pytest.raises(ValueError, match="symbol must be a non-empty string"):
        evaluate(None, symbol=symbol, **GRID)


def test_a_valid_symbol_leaves_the_history_refusals_as_they_were():
    with pytest.raises(ValueError, match="Not enough history: 19 returns"):
        evaluate(_trending_history(periods=20), symbol="BTC-USD", **GRID)


@pytest.mark.parametrize("symbol", ["BTC-USD", "EURUSD=X", " BTC-USD "])
def test_a_ticker_string_is_accepted_and_stored_verbatim(symbol):
    calls: list = []
    report = evaluate(_trending_history(), symbol=symbol, policies={"probe": _recording_policy(calls)}, **GRID)
    assert report.symbol == symbol
    assert len(calls) == report.test_size > 0        # the probe really is called on a valid run


def test_the_default_symbol_is_unchanged():
    assert evaluate(_trending_history(), **GRID).symbol == "BTC-USD"
