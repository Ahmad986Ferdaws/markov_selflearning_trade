"""logic_depth_study checks its estimator against the engine on five known days.

The module docstring promises that the incremental estimator is compared with
the engine's `estimate_transition_matrix` at "one train-region checkpoint plus
up to four test-region checkpoints". The only existing test asserts that the
engine's function was called at least once, so the train checkpoint, the
held-out condition, the cap of five and the 97-day stride could each change,
and the self-check could skip the held-out region entirely, without a failure.

Here analyze() runs on 2001 synthetic closes (2000 returns, split at 1400,
window 10) with the engine's function wrapped to record how many labels it was
given. The first 9 returns have no label, so a call made on day t sees t - 8
labels: day t = len + 8. The days must be 700 (split // 2) and the first four
held-out days divisible by 97.

load_or_fetch is patched out; no main() is called and nothing is written.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import scripts.logic_depth_study as logic_depth

WARMUP_WITHOUT_LABEL = 9      # window 10: returns 0..8 have no rolling mean yet


def _random_walk_frame() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 2001)))
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


def test_the_self_check_runs_on_one_train_day_and_four_held_out_days(monkeypatch):
    frame = _random_walk_frame()
    engine_estimator = logic_depth.estimate_transition_matrix
    lengths = []

    def recording_estimator(observed, *args, **kwargs):
        lengths.append(len(observed))
        return engine_estimator(observed, *args, **kwargs)

    def loader(symbol, years, **kwargs):
        return frame, None

    monkeypatch.setattr(logic_depth, "load_or_fetch", loader)
    monkeypatch.setattr(logic_depth, "estimate_transition_matrix", recording_estimator)

    res = logic_depth.analyze("S", 3, 10, 0.5)

    days = [length + WARMUP_WITHOUT_LABEL - 1 for length in lengths]
    split = int(2000 * logic_depth.TRAIN_FRAC)
    assert split == 1400
    assert days == [700, 1455, 1552, 1649, 1746]
    assert days[0] == split // 2
    assert all(day >= split and day % 97 == 0 for day in days[1:])
    assert res["n_scored"] == 2000 - 1 - split
