"""qualify_pair must refuse a constant FIRST leg too, not only a constant hedge leg.

With leg 1 constant there is nothing to regress: on log prices qualify_pair
returned a full diagnosis built from floating-point residue (beta=-0.000,
half-life=0.0d, rho1=0.00), and on raw prices it escaped as statsmodels'
'Invalid input, x is constant'. The hedge-leg guard keeps its own message.
"""

from __future__ import annotations

import pytest

from kalman.data import PairData, synthetic_pair
from kalman.pairs import PairDiagnostics, qualify_pair

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# successful qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

FIRST_LEG = ("qualify_pair: first leg is constant over the training window; "
             "there is no relationship to test")


def _pair(constant_first: bool = False, constant_hedge: bool = False) -> PairData:
    pair = synthetic_pair(n=600)[0]
    p1, p2 = pair.p1.copy(), pair.p2.copy()
    if constant_first:
        p1["Close"] = 50.0
    if constant_hedge:
        p2["Close"] = 50.0
    return PairData(p1, p2, pair.name1, pair.name2)


@pytest.mark.parametrize("use_log", [True, False])
def test_a_constant_first_leg_is_rejected(use_log):
    with pytest.raises(ValueError, match=FIRST_LEG):
        qualify_pair(_pair(constant_first=True), train_end=500, use_log=use_log)


@pytest.mark.parametrize("use_log", [True, False])
def test_a_constant_hedge_leg_keeps_its_own_message(use_log):
    with pytest.raises(ValueError, match="qualify_pair: hedge leg is constant over the "
                                         "training window; the OLS hedge ratio is undefined"):
        qualify_pair(_pair(constant_hedge=True), train_end=500, use_log=use_log)


def test_two_constant_legs_report_the_hedge_leg_first():
    with pytest.raises(ValueError, match="hedge leg is constant"):
        qualify_pair(_pair(constant_first=True, constant_hedge=True), train_end=500)


def test_a_first_leg_that_only_becomes_constant_after_the_window_is_accepted():
    pair = synthetic_pair(n=600)[0]
    p1 = pair.p1.copy()
    p1.iloc[500:, p1.columns.get_loc("Close")] = 50.0
    d = qualify_pair(PairData(p1, pair.p2, pair.name1, pair.name2), train_end=500)
    assert isinstance(d, PairDiagnostics)
    assert d.n_train == 500
