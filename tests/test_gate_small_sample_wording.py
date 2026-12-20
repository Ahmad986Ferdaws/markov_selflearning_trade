"""The small-sample warning of evaluate() does not point at numbers "below".

format_daily_report (app/services/evaluation.py) prints WARNINGS after every
table, and diagnose-cli prints the warnings after its numbers too, so "every
accuracy and trading number below is a small-sample estimate" ended a report
with nothing below it. The warning now says "number in this report"; its
prefix "Only N held-out test prediction(s) (<30)" is unchanged.

Offline and deterministic: a seeded 141-bar walk (140 returns); train_frac=0.85
gives split = int(140 * 0.85) = 119 and 20 held-out predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.evaluation import evaluate, format_daily_report


def _report():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 141)))
    frame = pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=141))
    return evaluate(frame, train_frac=0.85)


def test_the_small_sample_warning_refers_to_the_report_not_to_numbers_below():
    rep = _report()

    assert rep.accuracy.n == 20
    hits = [w for w in rep.warnings if "held-out test prediction(s) (<30)" in w]
    assert hits == [
        "Only 20 held-out test prediction(s) (<30): every accuracy and trading number in "
        "this report is a small-sample estimate, and a Sharpe over fewer than two days is "
        "reported as 0."
    ]


def test_no_warning_points_at_a_number_below():
    rep = _report()

    assert not any("number below" in w for w in rep.warnings)
    assert "number below" not in format_daily_report(rep)
