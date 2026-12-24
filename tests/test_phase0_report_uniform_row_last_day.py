"""run_phase0_report (app/services/regime.py) lists a state first seen on the last labelled day as a uniform row.

The report names the transition-matrix rows that estimate_transition_matrix
filled with 1/3s, from `set(states.iloc[:-1])`: the last label is left out
because it has no successor yet. Nothing pinned that slice. A state whose only
appearance is the final day has no outgoing transition, its row is the 1/3
fallback, and it is the very row the report's "Current regime feature" is read
from; counting the last day as evidence would hide that. load_or_fetch and
define_states are monkeypatched, so the labels are exactly the ones below and
nothing is read from disk.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services import regime as regime_module
from app.services.regime import estimate_transition_matrix, run_phase0_report

PREFIX = "Uniform fallback rows"
LINE = ("Uniform fallback rows (no observed transition out of the state; 1/3 each "
        "by construction, not an estimate): bull")


def _serve(monkeypatch, labels: list[str]) -> pd.Series:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 120))
    frame = pd.DataFrame({"Close": closes},
                         index=pd.date_range("2020-01-01", periods=120, freq="D"))
    states = pd.Series(labels, index=frame.index[-len(labels):])
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))
    monkeypatch.setattr(regime_module, "define_states", lambda returns, **kwargs: states)
    return states


def test_a_state_seen_only_on_the_last_labelled_day_is_named_as_a_uniform_row(monkeypatch):
    states = _serve(monkeypatch, ["sideways", "bear"] * 40 + ["bull"])
    assert len(states) == 81 and (states == "bull").sum() == 1      # the premise
    assert estimate_transition_matrix(states)[0].tolist() == [1 / 3, 1 / 3, 1 / 3]

    lines = run_phase0_report("X").splitlines()

    assert LINE in lines
    # directly under the matrix it qualifies
    assert lines[lines.index(LINE) - 1].endswith("]]")


def test_one_observed_transition_out_of_the_state_removes_the_line(monkeypatch):
    # the same labels with the single bull day moved one day earlier
    states = _serve(monkeypatch, ["sideways", "bear"] * 39 + ["sideways", "bull", "bear"])
    assert len(states) == 81 and (states == "bull").sum() == 1      # the premise
    assert estimate_transition_matrix(states)[0].tolist() == [0.0, 1.0, 0.0]

    report = run_phase0_report("X")

    assert PREFIX not in report
    assert "Transition matrix P" in report
