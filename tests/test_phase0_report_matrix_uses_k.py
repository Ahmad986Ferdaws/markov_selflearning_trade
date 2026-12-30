"""run_phase0_report estimates its transition matrix with the requested labelling.

The report tests check the header ("Labelling: zscore (k=...)"), the backtest
lines and the forecast, never that the printed matrix P and the stationary
distribution move with k. With `k=k` dropped from the define_states call in
run_phase0_report, `regime-cli --k 0.1` printed a header saying k=0.1 above a
matrix estimated at the default k=0.5. load_or_fetch is monkeypatched, so no
snapshot is read and nothing is downloaded; Sharpe and the regime mix are not
asserted on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.regime import (
    STATE_ORDER,
    define_states,
    estimate_transition_matrix,
    run_phase0_report,
    stationary_distribution,
)

MATRIX_HEADING = "Transition matrix P (rows: from bull, bear, sideways):\n"
STATIONARY_HEADING = "Stationary distribution:\n"


def _history(rows: int, seed: int = 0) -> pd.DataFrame:
    """A seeded random-walk Close frame with `rows` daily bars."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _serve(monkeypatch, frame: pd.DataFrame) -> None:
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))


def _expected_block(frame: pd.DataFrame, **labelling) -> tuple[str, str]:
    """The matrix and stationary lines the report must print for this labelling."""
    returns = frame["Close"].pct_change(fill_method=None).dropna()
    p = estimate_transition_matrix(define_states(returns, **labelling))
    pi = stationary_distribution(p)
    return (np.array2string(p, precision=4),
            ", ".join(f"{STATE_ORDER[i]}={pi[i]:.4f}" for i in range(len(STATE_ORDER))))


@pytest.mark.parametrize("k", [0.1, 1.0])
def test_the_printed_matrix_and_stationary_line_are_estimated_at_the_requested_k(monkeypatch, k):
    frame = _history(400, seed=0)
    _serve(monkeypatch, frame)
    matrix, stationary = _expected_block(frame, window=20, k=k)
    default_matrix, default_stationary = _expected_block(frame, window=20, k=0.5)
    assert (matrix, stationary) != (default_matrix, default_stationary)     # the premise
    assert matrix != default_matrix

    out = run_phase0_report(symbol="K-USD", window=20, k=k)

    assert f"Labelling: zscore (k={k})" in out
    assert MATRIX_HEADING + matrix + "\n" in out
    assert STATIONARY_HEADING + stationary + "\n" in out
    assert default_matrix not in out


def test_absolute_mode_prints_the_matrix_of_the_requested_thresholds(monkeypatch):
    frame = _history(400, seed=0)
    _serve(monkeypatch, frame)
    labelling = dict(window=20, mode="absolute", bull_thresh=0.004, bear_thresh=-0.003)
    matrix, stationary = _expected_block(frame, **labelling)
    default_matrix, default_stationary = _expected_block(frame, window=20, mode="absolute")
    assert matrix != default_matrix and stationary != default_stationary    # the premise

    out = run_phase0_report(symbol="ABS-USD", **labelling)

    assert MATRIX_HEADING + matrix + "\n" in out
    assert STATIONARY_HEADING + stationary + "\n" in out
    assert default_matrix not in out
