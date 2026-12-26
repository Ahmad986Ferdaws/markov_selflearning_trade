"""The regime-mix gate names the regime that dominates, whichever it is.

`evaluate` warns when one regime holds more than 80% of the test days and
names it: `dom = max(mix, key=mix.get)`. Every other imbalanced fixture in the
suite is sideways-dominated, and 'sideways' is also the alphabetically last
state, so `max(mix)` (no key) named the same regime there. Here the dominant
regime is bull, then bear, with a sideways minority present, so only the
largest share gives the right name.

Offline: a seeded synthetic price path, no I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.evaluation import evaluate

GATE = "Regime mix imbalanced: "


def _history(up: float) -> pd.DataFrame:
    """A steady drift of `up` per day with a short noisy burst every 25 days."""
    rows = 400
    rng = np.random.default_rng(1)
    rets = up + rng.normal(0, 0.002, rows)
    for start in range(25, rows, 25):
        rets[start:start + 3] = rng.normal(0, 0.02, 3)
    closes = 100 * np.cumprod(1 + np.array([0.0, *rets]))
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    return pd.DataFrame({"Close": closes}, index=idx)


def _gate_warnings(report) -> list[str]:
    return [w for w in report.warnings if w.startswith(GATE)]


def test_a_bull_dominated_test_window_is_named_bull_not_sideways():
    rep = evaluate(_history(0.01), grid_windows=(10,), grid_k=(0.5,))
    mix = rep.regime_mix
    # the premise first: bull dominates and a sideways minority is present
    assert "bull" in mix and "sideways" in mix
    assert mix["bull"] > 0.80
    assert _gate_warnings(rep) == [
        f"Regime mix imbalanced: 'bull' is {mix['bull']:.0%} of test days (>80%)."
    ]


def test_a_bear_dominated_test_window_is_named_bear_not_sideways():
    rep = evaluate(_history(-0.01), grid_windows=(10,), grid_k=(0.5,))
    mix = rep.regime_mix
    assert "bear" in mix and "sideways" in mix
    assert mix["bear"] > 0.80
    assert _gate_warnings(rep) == [
        f"Regime mix imbalanced: 'bear' is {mix['bear']:.0%} of test days (>80%)."
    ]
