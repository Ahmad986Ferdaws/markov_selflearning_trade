"""qualify_pair must refuse a constant hedge leg, as PairFilter.from_ols does.

qualify_pair regresses leg 1 on [leg 2, 1]. When leg 2 is constant over the
training window those two columns are collinear and np.linalg.lstsq returned
its minimum-norm solution, which was then reported as a hedge ratio
(ols_beta=1.117) with beta_sign_stable=True -- diagnostics for a regression
that has no slope. PairFilter.from_ols already refuses the same input
('hedge leg is constant over the training window; the OLS prior is
undefined'); qualify_pair now refuses it too, before any statistic is fitted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.data import PairData
from kalman.pairs import PairDiagnostics, qualify_pair

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# successful qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")


def _pair(p1: np.ndarray, p2: np.ndarray) -> PairData:
    idx = pd.bdate_range("2020-01-01", periods=len(p1))
    frame = lambda px: pd.DataFrame({"Open": px, "Close": px}, index=idx)
    return PairData(frame(p1), frame(p2), "A", "B")


def _walk(n: int = 300, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))


def test_constant_hedge_leg_is_rejected_on_log_prices():
    pair = _pair(_walk(), np.full(300, 50.0))
    with pytest.raises(ValueError, match="hedge leg is constant"):
        qualify_pair(pair, 200)


def test_constant_hedge_leg_is_rejected_on_raw_prices():
    pair = _pair(_walk(), np.full(300, 50.0))
    with pytest.raises(ValueError, match="hedge leg is constant"):
        qualify_pair(pair, 200, use_log=False)


def test_a_non_constant_hedge_leg_still_returns_diagnostics():
    p2 = _walk(seed=4)
    rng = np.random.default_rng(5)
    p1 = 1.3 * p2 + 20.0 + rng.normal(0.0, 0.5, 300)
    d = qualify_pair(_pair(p1, p2), 200)
    assert isinstance(d, PairDiagnostics)
    assert d.n_train == 200
    assert np.isfinite(d.ols_beta)
