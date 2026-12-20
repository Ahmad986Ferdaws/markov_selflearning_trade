"""robustness_study's three verdict flags can turn on as well as off.

In all 24 committed rows of results/robustness/summary.json `beats_persistence`
is False and every edge is exactly 0.0, so the tests that reproduce the record
never see the "real skill claim" flag turn on: a flag that could not turn on,
or a margin moved from 0.02 to 0.03, would reproduce the record just the same.
Here `_summarize` is called on small stand-in reports and each flag is pinned
from both sides of its threshold.

No engine code runs, no snapshot is read and nothing is written.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import scripts.robustness_study as study


def _report(*, edge: float = 0.0, baseline: float = 0.0, hold: float = 0.0) -> SimpleNamespace:
    accuracy = SimpleNamespace(
        n=100, hit_rate=0.9, balanced_accuracy=0.5 + edge,
        persistence_hit_rate=0.9, persistence_balanced=0.5,
        naive_hit_rate=0.6, naive_balanced=1 / 3,
    )
    policies = [
        SimpleNamespace(name="baseline", total_return=baseline, sharpe=0.0, num_trades=4),
        SimpleNamespace(name="buy_hold", total_return=hold, sharpe=0.0, num_trades=1),
    ]
    return SimpleNamespace(
        accuracy=accuracy, policies=policies, chosen_window=20, chosen_k=0.5,
        regime_mix={"bull": 0.3, "bear": 0.3, "sideways": 0.4},
        data_hash="0123456789abcdef", warnings=[],
    )


@pytest.mark.parametrize(("edge", "expected"), [(0.025, True), (0.015, False)])
def test_beats_persistence_needs_more_than_two_points_of_balanced_accuracy(edge, expected):
    row = study._summarize("SYN", _report(edge=edge))

    assert row["edge_vs_persist_bal"] == pytest.approx(edge)
    assert row["beats_persistence"] is expected


@pytest.mark.parametrize(
    ("baseline", "hold", "expected"),
    [(0.1, 0.0, True), (0.1, 0.1, False), (-0.2, -0.1, False)],
)
def test_beats_buyhold_needs_a_strictly_higher_baseline_return(baseline, hold, expected):
    row = study._summarize("SYN", _report(baseline=baseline, hold=hold))

    assert row["beats_buyhold"] is expected


@pytest.mark.parametrize(
    ("baseline", "hold", "expected"),
    [(-0.1, 0.1, True), (0.1, -0.1, True), (-0.1, 0.0, False)],
)
def test_any_policy_positive_needs_one_strictly_positive_return(baseline, hold, expected):
    row = study._summarize("SYN", _report(baseline=baseline, hold=hold))

    assert row["any_policy_positive"] is expected
