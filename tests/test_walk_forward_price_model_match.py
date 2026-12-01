"""walk_forward refuses to mix log-space signals with level sizing (or back).

docs/20-kalman-pairs.md says the LOG and LEVEL price representations are
'Never mixed', but walk_forward(pair, wf, lcfg, use_log=...) never compared
use_log with lcfg.price_model: a log-space beta (an elasticity) could be
sized as a share ratio, or a level beta as an elasticity, without any error.
"""

from __future__ import annotations

import pytest

from kalman import research as research_module
from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig, PriceModel
from kalman.research import VARIANTS, WalkForwardConfig, walk_forward

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

WF = WalkForwardConfig(train=400, validation=120, test=120)


@pytest.mark.parametrize("use_log, price_model", [
    (True, PriceModel.LEVEL),     # elasticity sized as a share ratio
    (False, PriceModel.LOG),      # share ratio sized as an elasticity
])
def test_a_mismatched_representation_is_refused_before_anything_runs(use_log, price_model,
                                                                    monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no fold may be qualified for a mismatched configuration")
    monkeypatch.setattr(research_module, "qualify_pair", boom)
    monkeypatch.setattr(research_module, "calibrate", boom)
    pair, _ = synthetic_pair(n=50)            # too short for any fold as well
    with pytest.raises(ValueError, match="price_model"):
        walk_forward(pair, WF, LedgerConfig(price_model=price_model), use_log=use_log)


def test_a_mismatch_is_refused_even_when_a_fold_would_fit(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("no fold may be qualified for a mismatched configuration")
    monkeypatch.setattr(research_module, "qualify_pair", boom)
    pair, _ = synthetic_pair(n=700)
    with pytest.raises(ValueError, match=r"use_log=True needs LedgerConfig\.price_model="
                                         r"PriceModel\.LOG"):
        walk_forward(pair, WF, LedgerConfig(price_model=PriceModel.LEVEL), use_log=True)


@pytest.mark.parametrize("use_log, price_model", [
    (True, PriceModel.LOG),
    (False, PriceModel.LEVEL),
])
def test_a_matching_representation_runs(use_log, price_model):
    pair, _ = synthetic_pair(n=700)
    res = walk_forward(pair, WF, LedgerConfig(price_model=price_model), use_log=use_log)
    assert len(res["folds"]) == 1
    assert set(res["aggregate"]) == set(VARIANTS)


def test_the_default_call_is_the_log_log_combination():
    pair, _ = synthetic_pair(n=700)
    default = walk_forward(pair, WF, LedgerConfig())
    explicit = walk_forward(pair, WF, LedgerConfig(price_model=PriceModel.LOG), use_log=True)
    assert default["aggregate"] == explicit["aggregate"]
