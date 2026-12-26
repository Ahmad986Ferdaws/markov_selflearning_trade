"""regime_feature labels with the caller's absolute thresholds.

regime_feature (app/services/regime.py) hands bull_thresh and bear_thresh on
to define_states. The runner's side of that call is pinned
(tests/test_runner_regime_call.py) and so is define_states itself
(tests/test_regime_absolute_inclusive_edges.py), but nothing checked the hop
in between: with the two keywords dropped, REGIME_MODE=absolute with
REGIME_BULL_THRESH / REGIME_BEAR_THRESH in .env would silently label the
legacy runner and the comparison replay at the default +/-2%.

History: blocks of five +1% days and five -1% days, ending on five +1% days,
so the last 3-day mean return is +1%: sideways at +/-2%, bull at +/-0.5%.
Every call uses mode="absolute", so no zscore warning is logged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.regime import (
    STATE_ORDER,
    define_states,
    estimate_transition_matrix,
    forecast,
    regime_feature,
)

RETURNS = ([0.01] * 5 + [-0.01] * 5) * 4 + [0.01] * 5


def _history() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(RETURNS) + 1, freq="D")
    closes = 100 * np.cumprod(1 + np.array([0.0, *RETURNS]))
    return pd.DataFrame({"Close": closes}, index=index)


def test_the_default_two_percent_thresholds_call_a_one_percent_trend_sideways():
    feat = regime_feature(_history(), window=3, mode="absolute")

    assert feat.state == "sideways"


def test_both_thresholds_reach_the_labelling_and_the_forecast():
    history = _history()

    feat = regime_feature(history, window=3, mode="absolute",
                          bull_thresh=0.005, bear_thresh=-0.005)

    returns = history["Close"].pct_change(fill_method=None).dropna()
    states = define_states(returns, window=3, mode="absolute",
                           bull_thresh=0.005, bear_thresh=-0.005)
    assert set(states) == {"bull", "bear", "sideways"}
    expected = forecast(estimate_transition_matrix(states), "bull", n_steps=1)
    assert feat.state == "bull"
    assert list(feat.p_next) == list(STATE_ORDER)
    assert [feat.p_next[s] for s in STATE_ORDER] == pytest.approx(list(expected))


def test_each_threshold_is_passed_on_by_itself():
    history = _history()
    default = regime_feature(history, window=3, mode="absolute")

    only_bear = regime_feature(history, window=3, mode="absolute", bear_thresh=-0.005)
    only_bull = regime_feature(history, window=3, mode="absolute", bull_thresh=0.005)

    assert only_bear.state == "sideways"
    assert only_bear.p_next != default.p_next       # the -1% runs are bear now
    assert only_bull.state == "bull"
