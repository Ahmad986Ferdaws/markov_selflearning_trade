"""The studies' divergence counters can count, and the logic studies refuse a bad hash.

The committed data has zero divergences between the argmax forecast and
persistence (the published claim), so no test ever saw a counter go above
zero: a counter that could never count would still reproduce "0 divergences".
Here a planted four-step return cycle makes every scored argmax leave the
diagonal, and the expected_hash refusal of both logic studies is exercised.

analyze() and _count_divergences() run in-process on synthetic data with
load_or_fetch patched out; no main() is called and nothing is written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import scripts.logic_depth_study as logic_depth
import scripts.long_history_study as long_history
import scripts.model_logic_study as model_logic


def _planted_frame() -> pd.DataFrame:
    steps = np.tile([0.03, -0.01, -0.03, 0.01], 150)
    closes = np.concatenate([[100.0], 100.0 * np.cumprod(1 + steps)])
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


def _patch(monkeypatch, frame: pd.DataFrame) -> None:
    def loader(symbol, years):
        return frame, None

    monkeypatch.setattr(logic_depth, "load_or_fetch", loader)
    monkeypatch.setattr(model_logic, "load_or_fetch", loader)


def test_every_scored_argmax_of_the_planted_cycle_is_counted_as_a_divergence(monkeypatch):
    frame = _planted_frame()
    _patch(monkeypatch, frame)

    res = logic_depth.analyze("SYN", 3, 2, 0.5)

    assert res["n_scored"] == 179
    assert res["divergences"] == 179
    assert res["min_prefix_self_prob"] == 0.0
    assert long_history._count_divergences(frame, 2, 0.5) == {
        "n_predictions": 179, "divergences": 179}


@pytest.mark.parametrize("study", [logic_depth, model_logic], ids=["logic_depth", "model_logic"])
def test_a_snapshot_hash_that_differs_from_the_run_record_is_refused(study, monkeypatch):
    _patch(monkeypatch, _planted_frame())

    with pytest.raises(ValueError, match="snapshot hash != run-record hash"):
        study.analyze("SYN", 3, 2, 0.5, expected_hash="0" * 64)
