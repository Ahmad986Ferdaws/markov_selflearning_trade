"""evaluate()'s 'Not enough history' refusal names the bound it applied.

The message used to stop at the count ("Not enough history: 79 returns"), and
evaluate-cli prints it verbatim; the two sibling refusals already say what they
compared against. It now adds the number of returns needed and where it comes
from. The prefix is unchanged, and so is the bound itself (its edge is pinned
in tests/test_evaluate_history_size.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

GRID = dict(grid_windows=(10,), grid_k=(0.5,))      # one config: fast, deterministic


def _history(rows: int, seed: int = 0) -> pd.DataFrame:
    """A seeded, strictly positive Close frame with `rows` daily bars (rows - 1 returns)."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.01, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def test_the_default_refusal_names_the_ninety_returns_it_needs():
    with pytest.raises(ValueError) as exc:
        evaluate(_history(80))

    assert str(exc.value) == (
        "Not enough history: 79 returns (need at least 90: min_train=60 plus 30)")


def test_the_bound_in_the_message_follows_min_train():
    with pytest.raises(ValueError) as exc:
        evaluate(_history(30), min_train=10)

    assert str(exc.value) == (
        "Not enough history: 29 returns (need at least 40: min_train=10 plus 30)")


@pytest.mark.parametrize("min_train", [60, 10])
def test_exactly_min_train_plus_30_returns_does_not_raise_this_message(min_train):
    report = evaluate(_history(min_train + 31), min_train=min_train, **GRID)

    assert report.train_size + report.test_size > 0
