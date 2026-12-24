"""Absolute-mode labelling (app/services/regime.py) is inclusive at both thresholds.

`states[rolling >= bull_thresh] = "bull"`, `states[rolling <= bear_thresh] =
"bear"`, sideways strictly between; the Phase 0 report prints the rule as
"Labelling: absolute (bull>=..., bear<=...)". Nothing pinned the edges: with
`>` or `<` a day whose trailing mean sits exactly on a threshold would match no
mask and silently drop out of the labels. 0.25 is exact in binary and the mean
of four equal values is exact, so these comparisons sit on the edge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.regime import define_states

IDX = pd.date_range("2024-01-01", periods=8)


def _labels(value: float) -> list[str]:
    returns = pd.Series([value] * 8, index=IDX)
    assert returns.rolling(4).mean().dropna().tolist() == [value] * 5      # exactly on the edge
    return define_states(returns, window=4, mode="absolute",
                         bull_thresh=0.25, bear_thresh=-0.25).tolist()


def test_a_mean_exactly_on_the_bull_threshold_is_bull():
    assert _labels(0.25) == ["bull"] * 5


def test_a_mean_exactly_on_the_bear_threshold_is_bear():
    assert _labels(-0.25) == ["bear"] * 5


def test_a_mean_strictly_between_the_thresholds_is_sideways():
    assert _labels(0.0) == ["sideways"] * 5


def test_every_labelled_window_day_gets_one_of_the_three_labels():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.0005, 0.02, 300),
                        index=pd.date_range("2020-01-01", periods=300, freq="D"))
    window = 20

    states = define_states(returns, window=window, mode="absolute",
                           bull_thresh=0.001, bear_thresh=-0.001)

    assert len(states) == len(returns) - window + 1      # no day fell through the masks
    assert set(states) == {"bull", "bear", "sideways"}
