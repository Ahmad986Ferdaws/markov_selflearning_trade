"""Rolling folds must fit on [tr0, tr1) only, not on everything before tr1.

With expanding=False the training window slides: fold k trains on
[120k, 400 + 120k). docs/20 lists "`tr0` ignored under rolling windows" as a
fixed review finding, but dropping train_start=train_start from the static-OLS
call or from either Kalman call in _variant_signals went unnoticed: those
variants then silently fit on [0, tr1), i.e. an expanding window under a
"rolling" label. The fits are recorded here and compared with the windows.
"""

from __future__ import annotations

import numpy as np
import pytest

import kalman.research as research
from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import WalkForwardConfig, walk_forward

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

ROLLING_TRAIN = [(0, 400), (120, 520), (240, 640)]


@pytest.fixture(scope="module")
def recorded():
    pair, _ = synthetic_pair(n=900, seed=4)
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    static_slopes: list[float] = []
    priors: list[tuple[np.ndarray, np.ndarray, bool]] = []
    real_static = research.signals_static_ols
    real_from_ols = research.PairFilter.from_ols

    def recording_static_ols(*args, **kwargs):
        z, beta = real_static(*args, **kwargs)
        static_slopes.append(float(beta[0]))
        return z, beta

    def recording_from_ols(y_train, p2_train, *args, **kwargs):
        priors.append((np.array(y_train), np.array(p2_train),
                       kwargs.get("adaptive") is not None))
        return real_from_ols(y_train, p2_train, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        # a fixed cell: calibrate's own likelihood grid also calls from_ols,
        # which would bury the six prior fits this file is about
        mp.setattr(research, "calibrate", lambda *a, **k: (1e-5, 1e-6, 1e-3, None))
        mp.setattr(research, "signals_static_ols", recording_static_ols)
        mp.setattr(research.PairFilter, "from_ols", staticmethod(recording_from_ols))
        res = walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120,
                                                   expanding=False), LedgerConfig())
    return y, x, res, static_slopes, priors


def test_the_run_is_three_rolling_folds(recorded):
    _, _, res, _, _ = recorded
    assert [fold["train"] for fold in res["folds"]] == ROLLING_TRAIN


def test_static_ols_slope_is_fitted_on_the_rolling_training_window(recorded):
    y, x, _, static_slopes, _ = recorded
    assert len(static_slopes) == 3
    for slope, (a, b) in zip(static_slopes, ROLLING_TRAIN, strict=True):
        assert slope == pytest.approx(np.polyfit(x[a:b], y[a:b], 1)[0], rel=1e-9)
    # from fold 1 on, the window no longer starts at bar 0: a fit on [0, tr1)
    # is a different number
    for slope, (_, b) in zip(static_slopes[1:], ROLLING_TRAIN[1:], strict=True):
        assert slope != pytest.approx(np.polyfit(x[:b], y[:b], 1)[0], rel=1e-9)


def test_both_kalman_priors_are_fitted_on_the_rolling_training_window(recorded):
    y, x, _, _, priors = recorded
    # fixed then adaptive, once per fold
    assert [adaptive for _, _, adaptive in priors] == [False, True] * 3
    windows = [w for w in ROLLING_TRAIN for _ in range(2)]
    for (y_train, x_train, _), (a, b) in zip(priors, windows, strict=True):
        np.testing.assert_array_equal(y_train, y[a:b])
        np.testing.assert_array_equal(x_train, x[a:b])
