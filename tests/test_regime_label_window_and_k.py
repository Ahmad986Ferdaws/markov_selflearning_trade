"""define_states and walk_forward_backtest (app/services/regime.py) refuse window < 2 and a NaN or negative k.

regime_feature and regime-cli already refuse both, but the two other public
entry points reached the labelling rule unchecked: k=nan labelled every day
"sideways", k=-1 labelled every day "bull", and window=1 or 0 labelled nothing,
so the backtest returned its all-zero result without a word. The shared
labelling function now applies regime_feature's rules, with the same messages.
Absolute mode never reads k, so k stays unchecked there. The data is synthetic
and seeded, so nothing is read from disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import define_states, regime_feature, walk_forward_backtest

WINDOW_MESSAGE = "regime window must be an integer >= 2"
K_MESSAGE = "regime k must be finite and non-negative"


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _returns() -> pd.Series:
    returns = _history()["Close"].pct_change(fill_method=None).dropna()
    assert len(returns) == 399
    return returns


@pytest.mark.parametrize("window", [1, 0, 2.0, True], ids=["one", "zero", "float", "bool"])
def test_define_states_refuses_a_window_that_is_not_an_integer_of_at_least_two(window):
    with pytest.raises(ValueError, match=WINDOW_MESSAGE):
        define_states(_returns(), window=window)


@pytest.mark.parametrize("k", [float("nan"), -1, float("inf")], ids=["nan", "negative", "inf"])
def test_define_states_refuses_a_k_that_is_not_finite_and_non_negative(k):
    with pytest.raises(ValueError, match=K_MESSAGE):
        define_states(_returns(), k=k)


def test_the_backtest_refuses_the_same_values():
    history = _history()

    with pytest.raises(ValueError, match=K_MESSAGE):
        walk_forward_backtest(history, k=float("nan"))
    with pytest.raises(ValueError, match=WINDOW_MESSAGE):
        walk_forward_backtest(history, window=1)


def test_the_messages_are_the_ones_regime_feature_gives():
    history = _history()

    for call in (lambda: regime_feature(history, window=1),
                 lambda: define_states(_returns(), window=1)):
        with pytest.raises(ValueError, match="regime window must be an integer >= 2, got 1"):
            call()
    for call in (lambda: regime_feature(history, k=-1),
                 lambda: define_states(_returns(), k=-1)):
        with pytest.raises(ValueError, match="regime k must be finite and non-negative, got -1"):
            call()


def test_the_window_is_checked_before_k():
    with pytest.raises(ValueError, match=WINDOW_MESSAGE):
        define_states(_returns(), window=1, k=float("nan"))


def test_the_smallest_window_and_k_zero_still_label():
    states = define_states(_returns(), window=2, k=0)

    assert len(states) == 398
    assert set(states) <= {"bull", "bear", "sideways"}
    assert "bull" in set(states) and "bear" in set(states)


def test_a_numpy_integer_window_labels_like_the_plain_one():
    returns = _returns()

    pd.testing.assert_series_equal(define_states(returns, window=np.int64(20)),
                                   define_states(returns, window=20))


def test_absolute_mode_still_ignores_k():
    # absolute mode labels from the thresholds alone; regime-cli and
    # .env.example document REGIME_K as inert there
    states = define_states(_returns(), mode="absolute", k=float("nan"))

    assert len(states) == 380
