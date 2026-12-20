"""Adaptive Q's reference volatility must come from the training window only.

walk_forward hands AdaptiveQ a sigma_ref measured on the fold's training bars
[tr0, tr1) (kalman/core.py: "reference vol — training data only"). A sigma_ref
taken over the whole series, over train+validation+test, or a constant, is
look-ahead (or no reference at all), and nothing else in the suite noticed
any of the three. The constructor is wrapped here to record what it is given.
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


@pytest.mark.parametrize("expanding", [True, False])
def test_sigma_ref_is_the_std_of_training_window_log_returns(monkeypatch, expanding):
    pair, _ = synthetic_pair(n=900, seed=4)
    y = np.log(pair.p1["Close"].to_numpy(float))
    seen: list[float] = []
    real = research.AdaptiveQ

    def recording_adaptive_q(*args, **kwargs):
        ad = real(*args, **kwargs)
        seen.append(ad.sigma_ref)
        return ad

    monkeypatch.setattr(research, "AdaptiveQ", recording_adaptive_q)
    # sigma_ref does not depend on the calibrated Q/R; a fixed cell skips the
    # 16-filter likelihood grid per fold and keeps this file fast
    monkeypatch.setattr(research, "calibrate", lambda *a, **k: (1e-5, 1e-6, 1e-3, None))
    res = walk_forward(pair, WalkForwardConfig(train=400, validation=120, test=120,
                                               expanding=expanding), LedgerConfig())

    trains = [fold["train"] for fold in res["folds"]]
    assert len(trains) == 3
    # one AdaptiveQ per fold, built from that fold's [tr0, tr1) and nothing later
    assert seen == [float(np.std(np.diff(y[a:b]), ddof=1)) for a, b in trains]
    # the reference moves with the window: it is not one series-wide constant
    assert len(set(seen)) == 3
