"""walk_forward must pick the validation-Sharpe argmax, first grid cell on ties.

The (entry_z, exit_z) each variant trades in a test window is chosen on the
validation window from the predeclared grid, with a strict `s > best`: on
equal Sharpes the EARLIER cell wins. Ties are common (a variant that never
enters on validation scores 0.0 in every cell), so `>=` would silently move
those folds to the last tied cell and change the test results. Every choice
is rebuilt here from the fold's own calibration and compared.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.data import synthetic_pair
from kalman.ledger import LedgerConfig
from kalman.research import (VARIANTS, WalkForwardConfig, _variant_signals, backtest,
                             health_from_signal, perf_metrics, walk_forward)
from kalman.strategy import StrategyConfig

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    """One entry per (fold, non-cash variant): the validation Sharpe of every
    grid cell, recomputed outside walk_forward, next to the pair it chose."""
    pair, _ = synthetic_pair(n=900, seed=4)
    wf = WalkForwardConfig(train=400, validation=120, test=120)
    res = walk_forward(pair, wf, LedgerConfig())
    y = np.log(pair.p1["Close"].to_numpy(float))
    x = np.log(pair.p2["Close"].to_numpy(float))
    out = []
    for fi, fold in enumerate(res["folds"]):
        tr0, tr1 = fold["train"]
        cal = fold["calibrated"]
        sigma_ref = float(np.std(np.diff(y[tr0:tr1]), ddof=1))
        for v in VARIANTS:
            if v == "cash":
                continue
            z, b, _ = _variant_signals(v, y, x, tr1, cal["q_beta"], cal["q_alpha"], cal["r"],
                                       sigma_ref, train_start=tr0)
            h = health_from_signal(z)
            sharpes = [perf_metrics(backtest(pair, z, b, StrategyConfig(entry_z=e, exit_z=ex),
                                             LedgerConfig(), h, *fold["validation"]))["sharpe"]
                       for e, ex in wf.entry_exit_grid]
            m = res["by_variant"][v][fi]
            out.append({"fold": fi, "variant": v, "sharpes": sharpes,
                        "chosen": (m["chosen_entry_z"], m["chosen_exit_z"])})
    return out


def test_every_fold_and_variant_trades_the_best_validation_cell(cases):
    grid = WalkForwardConfig().entry_exit_grid
    assert len(cases) == 3 * (len(VARIANTS) - 1) == 15
    for c in cases:
        # np.argmax returns the FIRST maximum, which is the tie rule
        assert c["chosen"] == grid[int(np.argmax(c["sharpes"]))], (c["fold"], c["variant"])


def test_the_fixture_exercises_ties_and_non_first_picks(cases):
    grid = WalkForwardConfig().entry_exit_grid
    tied = [c for c in cases if c["sharpes"].count(max(c["sharpes"])) > 1]
    non_first = [c for c in cases if c["chosen"] != grid[0]]
    # without a tie the strict `>` is untested; without a non-first pick a
    # hard-coded grid[0] would pass
    assert tied
    assert non_first
