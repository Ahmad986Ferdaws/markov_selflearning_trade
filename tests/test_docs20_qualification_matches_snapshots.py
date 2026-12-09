"""docs/20's SPY/QQQ qualification numbers, pinned against the 20-year snapshots.

docs/20-kalman-pairs.md 'Findings' quotes the proper Engle-Granger p on the
train half (0.43) and on fold 0's expanding train window (0.83), the raw
residual-ADF p (0.21) and the residual half-life (194 days). No test tied
those numbers to the pinned data, so a change to qualify_pair (for example
reporting the anti-conservative residual-ADF p as 'EG' again) or a re-pinned
snapshot could silently leave the prose stale. Offline: reads data/snapshots.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import kalman
from kalman.data import load_pair_from_snapshots
from kalman.pairs import qualify_pair

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# successful qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

ROOT = Path(kalman.__file__).resolve().parent.parent
DOC = ROOT / "docs" / "20-kalman-pairs.md"
SNAPSHOTS = ROOT / "data" / "snapshots"


@pytest.fixture(scope="module")
def pair():
    return load_pair_from_snapshots("SPY", "QQQ", snap_dir=SNAPSHOTS)


def test_train_half_numbers_match_docs20(pair):
    d = qualify_pair(pair, train_end=int(len(pair) * 0.5))
    assert round(d.eg_pvalue, 2) == 0.43
    assert round(d.resid_adf_pvalue, 2) == 0.21
    assert round(d.half_life_days) == 194


def test_fold0_engle_granger_p_matches_docs20(pair):
    d0 = qualify_pair(pair, 1000)          # fold 0's expanding train window
    assert round(d0.eg_pvalue, 2) == 0.83


def test_docs20_still_quotes_the_pinned_numbers():
    text = DOC.read_text(encoding="utf-8")
    for quoted in ("p ≈ 0.43", "(0.83 on fold 0)", "residual-ADF p ≈ 0.21", "half-life ≈ 194"):
        assert quoted in text, quoted
