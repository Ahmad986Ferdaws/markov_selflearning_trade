"""Pins beta_split_drift as an absolute difference.

PairDiagnostics documents it as |beta_first_half - beta_second_half|. Every
other fixture has the first-half hedge ratio at or above the second-half one,
so the signed difference `b1 - b2` passed the suite; with a rising hedge ratio
kalman-cli pairs would then have printed a negative 'drift'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.data import PairData
from kalman.pairs import qualify_pair


def _level_pair(beta_first: float, beta_second: float) -> PairData:
    rng = np.random.default_rng(0)
    c2 = np.abs(50 + np.cumsum(rng.normal(0, 1, 400))) + 10
    beta = np.where(np.arange(400) < 200, beta_first, beta_second)
    c1 = beta * c2 + 5 + rng.normal(0, 0.01, 400)
    idx = pd.bdate_range("2020-01-01", periods=400)
    return PairData(pd.DataFrame({"Open": c1, "Close": c1}, index=idx),
                    pd.DataFrame({"Open": c2, "Close": c2}, index=idx), "A", "B")


def test_drift_is_positive_when_the_second_half_hedge_ratio_is_the_larger():
    d = qualify_pair(_level_pair(1.0, 2.0), 400, use_log=False)
    assert d.beta_split_drift == pytest.approx(1.0, abs=0.01)
    assert d.beta_split_drift > 0
    assert d.beta_sign_stable is True
    assert "split-drift=1.000" in d.summary()


def test_mirrored_halves_give_the_same_positive_drift():
    d = qualify_pair(_level_pair(2.0, 1.0), 400, use_log=False)
    assert d.beta_split_drift == pytest.approx(1.0, abs=0.01)
    assert d.beta_split_drift > 0
    assert d.beta_sign_stable is True
    assert "split-drift=1.000" in d.summary()
