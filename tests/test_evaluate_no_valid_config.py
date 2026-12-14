"""evaluate() refuses when no (window, k) produces a train prediction, and skips one that cannot.

During selection (app/services/evaluation.py) a candidate whose train walk
scores no prediction is skipped, and when every candidate is skipped evaluate()
raises "No valid (window, k) configuration produced predictions on train".
Neither the skip nor the message was pinned anywhere in tests/.

Offline and deterministic: a seeded 400-bar walk, so 399 returns, split 279,
min_train 60. A window of 300 labels nothing before split - 1, so it never
scores a train day; it stays below the 399 returns so a window-length check
cannot pre-empt this refusal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services.evaluation import evaluate

NO_VALID = r"^No valid \(window, k\) configuration produced predictions on train$"


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def test_a_grid_where_no_config_scores_a_train_day_is_refused_with_the_exact_message():
    history = _frame()
    assert len(history) - 1 == 399 and int(399 * 0.7) == 279

    with pytest.raises(ValueError, match=NO_VALID):
        evaluate(history, grid_windows=(300,), grid_k=(0.5,))


def test_an_unusable_config_is_skipped_not_fatal():
    report = evaluate(_frame(), grid_windows=(300, 10), grid_k=(0.5,))

    assert report.chosen_window == 10
