"""qualify_pair must not call a collinear pair 'unremarkable'.

When the two legs are (almost) perfectly collinear, statsmodels' coint() emits
a CollinearityWarning and returns p=0.0. qualify_pair read that as the best
possible Engle-Granger result and printed 'diagnostics unremarkable (NOT proof
of edge)' -- reachable from the CLI, where one symbol used to be paired with
itself. The warning is now turned into the first verdict note.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from kalman import pairs as pairs_module
from kalman.data import PairData, synthetic_pair
from kalman.pairs import qualify_pair

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

COLLINEAR_NOTE = ("legs are (almost) perfectly collinear: "
                  "the Engle-Granger p-value is not reliable")


def _self_pair(n: int = 600) -> PairData:
    rng = np.random.default_rng(7)
    px = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    idx = pd.bdate_range("2020-01-01", periods=n)
    leg = pd.DataFrame({"Open": px, "Close": px}, index=idx)
    return PairData(leg, leg.copy(), "A", "A")


# the residual of a series regressed on itself is all zeros, so the reference
# ADF's own regressions are rank-deficient; that is expected for this input
@pytest.mark.filterwarnings("ignore:The design matrix is rank-deficient")
# newer statsmodels also takes log(0) of that all-zero residual's variance
@pytest.mark.filterwarnings("ignore:divide by zero encountered in log:RuntimeWarning")
def test_identical_legs_get_the_collinear_note_first_not_an_unremarkable_verdict():
    d = qualify_pair(_self_pair(), 600)
    assert d.verdict.startswith(COLLINEAR_NOTE)
    assert d.verdict != "diagnostics unremarkable (NOT proof of edge)"
    assert "unremarkable" not in d.verdict


def test_a_normal_synthetic_pair_is_not_called_collinear():
    d = qualify_pair(synthetic_pair(n=900)[0], 800)
    assert "collinear" not in d.verdict


def test_other_warnings_from_coint_are_passed_through_not_swallowed(monkeypatch):
    def noisy_coint(y0, y1):
        warnings.warn("something else went wrong", RuntimeWarning, stacklevel=1)
        return -3.0, 0.2, None

    monkeypatch.setattr(pairs_module, "coint", noisy_coint)
    with pytest.warns(RuntimeWarning, match="something else went wrong"):
        d = qualify_pair(synthetic_pair(n=900)[0], 800)
    assert "collinear" not in d.verdict
