"""The single-regime fallback of evaluate() keeps the earliest grid entry on a tie.

When no (window, k) config has two regimes at >= 10% of train days each,
evaluate() (app/services/evaluation.py) reports the least-collapsed one:
`min(candidates, key=max_share)`. The docstring promises "a tie goes to the
earliest grid entry" for the ranked branch only, and
tests/test_evaluate_selection_fallback.py always gives the configs different
majority shares. A flat or one-regime asset ties EVERY config at the same
share, and that tie then decides which (window, k) lands in the run record
and its content hash; `min(reversed(candidates), ...)` left the suite green.

Offline and deterministic: 401 seeded closes give 400 returns;
causal_states is monkeypatched to return the same labels for every
(window, k): 'bull' with a 'bear' every 40th day (2.5% bear), so no config
reaches the 10% floor and every majority share is equal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate

N_RETURNS = 400
FALLBACK_PREFIX = "No (window, k) produced >=2 well-represented regimes on train"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(86)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, N_RETURNS + 1)))
    return pd.DataFrame({"Close": closes},
                        index=pd.bdate_range("2019-01-01", periods=N_RETURNS + 1))


def _same_labels_for_every_config(monkeypatch) -> list[tuple[int, float]]:
    labels = [("bear" if i % 40 == 39 else "bull") for i in range(N_RETURNS)]
    assert labels.count("bear") / N_RETURNS == 0.025
    asked: list[tuple[int, float]] = []

    def fake_causal_states(returns, window, k, **kwargs):
        asked.append((window, k))
        return list(labels)

    monkeypatch.setattr(evaluation, "causal_states", fake_causal_states)
    return asked


def test_a_tie_on_majority_share_goes_to_the_first_window_and_k_given(monkeypatch):
    asked = _same_labels_for_every_config(monkeypatch)

    rep = evaluate(_frame(), grid_windows=(20, 10), grid_k=(0.5, 0.3))

    assert (rep.chosen_window, rep.chosen_k) == (20, 0.5)
    assert rep.warnings[0].startswith(FALLBACK_PREFIX)
    # all four configs were scored, so the tie was a real four-way one
    assert asked[:4] == [(20, 0.5), (20, 0.3), (10, 0.5), (10, 0.3)]


def test_the_same_tie_with_the_grid_reversed_goes_to_the_other_corner(monkeypatch):
    _same_labels_for_every_config(monkeypatch)

    rep = evaluate(_frame(), grid_windows=(10, 20), grid_k=(0.3, 0.5))

    assert (rep.chosen_window, rep.chosen_k) == (10, 0.3)
    assert rep.warnings[0].startswith(FALLBACK_PREFIX)
