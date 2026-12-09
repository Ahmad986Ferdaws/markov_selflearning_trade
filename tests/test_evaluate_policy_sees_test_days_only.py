"""evaluate() hands an injected policy only held-out test days, and today's state.

The (window, k) selection walk on the train region runs the default policies
only: a caller's policy (an LLM agent, in Phase C) called there would be billed
for train days and would see the data selection is made on. And the
PolicyContext a policy receives carries today's regime label, never
tomorrow's. Nothing pinned either; tests/test_evaluate_symbol_validation.py
only checks that a refused run never calls the policy.

Offline and deterministic: a seeded 400-bar history with drift that flips sign
every 50 bars, and a recording policy that always returns flat.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.evaluation import DEFAULT_POLICIES, causal_states, evaluate


def _alternating_drift_history() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    drift = np.where((np.arange(400) // 50) % 2 == 0, 0.015, -0.015)
    closes = 100 * np.exp(np.cumsum(drift + rng.normal(0.0, 0.012, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def test_an_injected_policy_is_called_once_per_test_day_with_that_days_state():
    history = _alternating_drift_history()
    seen: list[tuple[int, str, float]] = []

    def probe(ctx):
        seen.append((ctx.day_index, ctx.state, ctx.prev_pos))
        return 0.0

    report = evaluate(history, symbol="X", policies={**DEFAULT_POLICIES, "probe": probe})

    rets = history.Close.pct_change(fill_method=None).iloc[1:]
    n = len(rets)
    split = int(n * 0.7)
    assert (n, split) == (399, 279)

    # no train-region day, and exactly once per scored test day
    days = [day for day, _, _ in seen]
    assert days == list(range(split, n - 1))
    assert len(seen) == report.test_size == 119

    # the state handed over is today's label, not tomorrow's
    states = causal_states(rets, report.chosen_window, report.chosen_k)
    assert all(state == states[day] for day, state, _ in seen)

    assert seen[0][2] == 0.0
