"""Prices after the train region cannot change which (window, k) is selected.

evaluate() (app/services/evaluation.py) walks the selection pass to
`split - 1`, so the last target it scores, states[t + 1], is still a train-day
label. Walking to `split` instead would score one test-region label during
selection. The suite noticed that only through committed-record comparisons;
no test stated the property, so regenerating the records would hide a leak.

Three histories share every return before the split and differ after it: the
first test-region return is left alone, raised by 15 points, or lowered by 15
points. The premise check shows the label at `split` really does differ
between them, so a selection that read it could differ too. Offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import causal_states, evaluate

N_RETURNS = 399
SPLIT = int(N_RETURNS * 0.7)
JUMPS = (0.0, 0.15, -0.15)


def _history(jump: float) -> pd.DataFrame:
    r = np.random.default_rng(3).normal(0.0005, 0.02, N_RETURNS)
    r[SPLIT:] += jump
    closes = 100 * np.cumprod(np.r_[1, 1 + r])
    return pd.DataFrame({"Close": closes},
                        index=pd.bdate_range("2019-01-01", periods=N_RETURNS + 1))


def _returns(history: pd.DataFrame) -> pd.Series:
    return history["Close"].pct_change(fill_method=None).iloc[1:]


def test_the_three_histories_agree_before_the_split_and_differ_at_it():
    base, up, down = (_returns(_history(jump)) for jump in JUMPS)

    assert len(base) == N_RETURNS
    assert base.iloc[:SPLIT].equals(up.iloc[:SPLIT])
    assert base.iloc[:SPLIT].equals(down.iloc[:SPLIT])
    # the first test-region label is one a leaking selection would have scored
    assert causal_states(base, 10, 0.5)[SPLIT] == "bull"
    assert causal_states(down, 10, 0.5)[SPLIT] == "sideways"
    assert causal_states(base, 10, 0.5)[:SPLIT] == causal_states(down, 10, 0.5)[:SPLIT]


@pytest.mark.parametrize("grid", [
    {"grid_windows": (10,), "grid_k": (0.5,)},
    {},                                             # the default grid
], ids=["single-config", "default-grid"])
def test_selection_is_identical_whatever_happens_after_the_split(grid):
    base, up, down = (evaluate(_history(jump), symbol="SYN", **grid) for jump in JUMPS)

    for other in (up, down):
        # exact: every input the selection may read is identical
        assert other.train_best_score == base.train_best_score
        assert other.chosen_window == base.chosen_window
        assert other.chosen_k == base.chosen_k
    # the jump is real: the held-out result is allowed to, and does, move
    assert down.policies != base.policies
