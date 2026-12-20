"""run_phase0_report (app/services/regime.py) flags transition-matrix rows that are not estimates.

estimate_transition_matrix gives a state with no observed outgoing transition
a uniform 1/3 row. Its docstring says so, but the printed matrix did not: a
never-seen bull row read "[0.3333 0.3333 0.3333]" like any estimate, and
sparse_cell_warnings only reports cells with 0 < count < 20. The report now
names those rows under the matrix. load_or_fetch is monkeypatched, so no
snapshot is read and nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import (
    STATE_ORDER,
    define_states,
    estimate_transition_matrix,
    run_phase0_report,
)

PREFIX = "Uniform fallback rows"
LINE = ("Uniform fallback rows (no observed transition out of the state; 1/3 each "
        "by construction, not an estimate): ")


def _frame(closes: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=len(closes), freq="D"))


def _serve(monkeypatch, frame: pd.DataFrame) -> None:
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))


def test_a_steady_decline_flags_the_bull_and_sideways_rows(monkeypatch):
    frame = _frame(100 * np.cumprod(np.full(300, 0.995)))
    states = define_states(frame["Close"].pct_change(fill_method=None).dropna())
    assert set(states) == {"bear"}                                  # the premise
    p = estimate_transition_matrix(states)
    assert p[0].tolist() == p[2].tolist() == [1 / 3, 1 / 3, 1 / 3]  # filled in, not estimated
    _serve(monkeypatch, frame)

    lines = run_phase0_report(symbol="X").splitlines()

    assert LINE + "bull, sideways" in lines
    # directly under the matrix it qualifies
    assert lines[lines.index(LINE + "bull, sideways") - 1].endswith("]]")


def test_a_matrix_with_evidence_in_every_row_prints_no_such_line(monkeypatch):
    rng = np.random.default_rng(1)
    frame = _frame(100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 400)))
    states = define_states(frame["Close"].pct_change(fill_method=None).dropna(), window=5, k=0.3)
    assert set(states.iloc[:-1]) == set(STATE_ORDER)                # the premise
    _serve(monkeypatch, frame)

    out = run_phase0_report(symbol="X", window=5, k=0.3)

    assert PREFIX not in out
    assert "Transition matrix P" in out


def test_only_the_rows_without_evidence_are_named(monkeypatch):
    # seed 1 at the default window and k never labels a bull day
    rng = np.random.default_rng(1)
    frame = _frame(100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 400)))
    states = define_states(frame["Close"].pct_change(fill_method=None).dropna())
    assert set(states) == {"bear", "sideways"}                      # the premise
    _serve(monkeypatch, frame)

    lines = run_phase0_report(symbol="X").splitlines()

    assert LINE + "bull" in lines
