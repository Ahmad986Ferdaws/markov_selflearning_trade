"""Pins that long_history_study counts divergences on the configuration it selected.

run_one's '0 divergences' identity claim is only meaningful for the window and
k the train-only selection actually chose; counted on another window it would
be a number about a different model. Hard-coding the window passed to
_count_divergences passed the suite.

`study.OUT` is pointed at tmp_path and `load_or_fetch` is replaced, so nothing
under results/ is touched and no snapshot or network is used. One real
evaluate() runs on 600 synthetic days.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import scripts.long_history_study as study


def _synthetic_history(periods: int = 600) -> pd.DataFrame:
    """The history of tests/test_long_history_study_exit_code.py: alternating drift."""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=periods, freq="D")
    drift = np.where((np.arange(periods) // 50) % 2 == 0, 0.015, -0.015)
    closes = 100 * np.cumprod(1 + drift + rng.normal(0, 0.012, periods))
    return pd.DataFrame({"Close": closes}, index=idx)


def test_identity_check_runs_once_on_the_selected_window_and_k(tmp_path, monkeypatch):
    history = _synthetic_history()
    canned = {"n_predictions": 7, "divergences": 0}
    calls = []

    def recorder(hist, window, k, **kwargs):
        calls.append((hist, window, k))
        return canned

    monkeypatch.setattr(study, "OUT", tmp_path / "long_history")
    monkeypatch.setattr(study, "load_or_fetch", lambda symbol, **kwargs: (history, None))
    monkeypatch.setattr(study, "_count_divergences", recorder)

    row = study.run_one("AAA", 3)

    assert "error" not in row
    # the fixture must not select the first grid entry, or a hard-coded default would pass
    assert row["chosen_window"] != 10
    assert row["chosen_window"] in study.GRID_WINDOWS and row["chosen_k"] in study.GRID_K
    assert len(calls) == 1
    hist, window, k = calls[0]
    assert hist is history
    assert (window, k) == (row["chosen_window"], row["chosen_k"])
    assert row["identity_check"] is canned
