"""The duration model and the memory-2 chain can report a win when there is one.

docs/19 concludes that neither a duration-aware predictor nor second-order
memory rescues the model. On the committed data both edges sit within about
0.02 of zero and `diag_dominant_visited` is True in every run, so nothing
showed that either predictor could report a win, or that the dominance check
could come out False: a predictor that could never beat persistence would
reproduce the same record.

This is a positive control, not a result. A planted four-step return cycle
(the one tests/test_logic_studies_planted_divergence.py uses for the
first-order divergence counter) switches state every day, so persistence is
always wrong; the duration model and the memory-2 chain must both see that
and score well above it. Do not quote these numbers as performance.

analyze() runs in-process with load_or_fetch patched out; no main() is called
and nothing is written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.logic_depth_study as logic_depth
import scripts.model_logic_study as model_logic


@pytest.fixture(autouse=True)
def _planted_cycle(monkeypatch):
    steps = np.tile([0.03, -0.01, -0.03, 0.01], 150)
    closes = np.concatenate([[100.0], 100.0 * np.cumprod(1 + steps)])
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    frame = pd.DataFrame({"Close": closes}, index=idx)

    def loader(symbol, years, **kwargs):
        return frame, None

    monkeypatch.setattr(logic_depth, "load_or_fetch", loader)
    monkeypatch.setattr(model_logic, "load_or_fetch", loader)


def test_the_dominance_check_reports_false_when_no_state_ever_persists():
    res = model_logic.analyze("SYN", 3, 2, 0.5)

    assert res["diag_dominant_visited"] is False
    assert res["matrix_diag"] == [0, 0, 0]
    assert res["occupancy"] == {"bull": 149, "bear": 150, "sideways": 300}
    assert res["max_hazard_with_support"] == 1.0


def test_the_duration_model_beats_persistence_on_the_planted_cycle():
    duration = model_logic.analyze("SYN", 3, 2, 0.5)["duration_model"]

    assert duration["n"] == duration["attempts"] == duration["switch_days"] == 179
    assert duration["dur_hits"] == duration["dur_switch_hits"] == 135
    assert duration["per_hits"] == 0
    assert duration["edge"] == 0.75419


def test_the_memory_two_chain_beats_persistence_on_the_planted_cycle():
    res = logic_depth.analyze("SYN", 3, 2, 0.5)

    assert res["m2"] == {
        "scored": 179, "attempts": 179, "switchy_contexts": 4,
        "hit_rate": 1.0, "persist_hit_rate": 0.0, "edge": 1.0,
    }
