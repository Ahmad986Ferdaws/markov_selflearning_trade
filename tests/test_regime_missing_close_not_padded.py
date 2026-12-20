"""regime.py never lets pandas pad a missing close before taking returns.

pyproject allows pandas >= 2.2, whose pct_change() default is
fill_method="pad": a NaN close is replaced by the previous close, which makes a
0% return on the gap day and hides the gap from the labelling. pandas 3 does
not pad, and CI only runs pandas 3, so the keyword is pinned with a recorder
around pd.Series.pct_change rather than by output. load_or_fetch is
monkeypatched, so no snapshot is read and nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache, regime
from app.services.regime import (
    STATE_ORDER,
    RegimeFeature,
    define_states,
    estimate_transition_matrix,
    forecast,
    regime_feature,
    run_phase0_report,
    walk_forward_backtest,
)


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.fixture
def pct_change_calls(monkeypatch):
    """Every pd.Series.pct_change call must pass fill_method=None by keyword."""
    calls: list[dict] = []
    original = pd.Series.pct_change

    def recorder(self, *args, **kwargs):
        calls.append(kwargs)
        assert "fill_method" in kwargs and kwargs["fill_method"] is None, (
            f"pct_change called without fill_method=None: args={args!r}, kwargs={kwargs!r}")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.Series, "pct_change", recorder)
    return calls


def test_regime_feature_passes_fill_method_none(pct_change_calls):
    regime_feature(_history())
    assert len(pct_change_calls) == 1


def test_walk_forward_backtest_passes_fill_method_none(pct_change_calls):
    walk_forward_backtest(_history())
    assert len(pct_change_calls) == 1


def test_run_phase0_report_passes_fill_method_none_on_every_call(monkeypatch, pct_change_calls):
    frame = _history()
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))
    run_phase0_report(symbol="X")
    # the report's own returns, regime_feature, and the two backtests
    assert len(pct_change_calls) == 4


def test_a_missing_close_is_labelled_as_a_gap_not_as_a_flat_day():
    frame = _history()
    frame.iloc[200, 0] = np.nan

    returns = frame["Close"].pct_change(fill_method=None).dropna()
    assert len(returns) == len(frame) - 3   # the gap removes two returns, not zero
    states = define_states(returns, window=20, k=0.5)
    dist = forecast(estimate_transition_matrix(states), states.iloc[-1], n_steps=1)
    expected = RegimeFeature(
        state=states.iloc[-1],
        p_next={STATE_ORDER[i]: float(dist[i]) for i in range(len(STATE_ORDER))},
    )

    assert regime.regime_feature(frame) == expected
