"""evaluate() says so when the chosen window could not label every reported train day.

DailyReport.train_size is split - min_train whatever the rolling window's
warm-up took. On the pinned BTC-USD 3-year snapshot a 500-day window wins the
selection with a train balanced accuracy of 0.976 under "Train days: 706",
while only 267 of those days had a label. A gate of
app/services/evaluation.py now appends "Only N of M train days could be
labelled with window=W" when the chosen window leaves train days unlabelled.
train_size itself is unchanged.

Its prefix is distinct from the small-sample gate's
"Only N held-out test prediction(s) (<30)". Offline and deterministic: the
pinned snapshot, no network.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.services.evaluation import evaluate

ROOT = Path(__file__).resolve().parent.parent
PINNED = ROOT / "data" / "snapshots" / "BTC-USD_3y.pkl"
GATE_MARKER = "train days could be labelled with window="


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if GATE_MARKER in w]


def test_a_500_day_window_that_wins_is_reported_with_the_days_it_could_label():
    rep = evaluate(pd.read_pickle(PINNED), grid_windows=(10, 20, 30, 500),
                   grid_k=(0.02, 0.05, 0.1, 0.2, 0.5))

    assert rep.chosen_window == 500
    assert rep.train_size == 706                    # still the whole walked region
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Only 267 of 706 train days could be labelled with window=500:")
    assert hits[0].endswith("not comparable with shorter windows scored on all of them.")
    assert "held-out test prediction" not in hits[0]


def test_the_default_grid_labels_every_train_day_and_is_not_flagged():
    rep = evaluate(pd.read_pickle(PINNED))

    assert rep.chosen_window in (10, 20, 30)
    assert rep.train_size == 706
    assert _gate_hits(rep) == []
