"""Pins for two details of innovation_diagnostics no other test reaches.

`start` drops the records before it from every statistic (walk_forward passes
the first out-of-sample bar), and coverage_95 counts |z| <= 1.96 with the bound
included. tests/test_health_gates_degenerate.py never passes `start` and its
fifty records hold no |z| between 1.64 and 1.96, so reading `recs` instead of
`recs[start:]`, or a 90% bound in place of the 95% one, went unnoticed.
"""

from __future__ import annotations

import numpy as np

from kalman.core import StepRecord
from kalman.research import innovation_diagnostics


def _rec(t: int, z: float) -> StepRecord:
    return StepRecord(t=t, observed=True, x_prior=np.zeros(2), P_prior=np.eye(2),
                      innovation=z, innovation_var=1.0, z=z, gain=None,
                      x_post=np.zeros(2), P_post=np.eye(2), loglik=None, nis=z * z)


def _records(zs: list[float]) -> list[StepRecord]:
    return [_rec(t, z) for t, z in enumerate(zs)]


# ten wild bars, then five just inside the bound, five just outside, two small
_ZS = [5.0] * 10 + [1.9] * 5 + [1.97] * 5 + [0.1, -0.2]


def test_start_drops_the_records_before_it_from_every_statistic():
    recs = _records(_ZS)
    assert len(recs) == 22
    from_start = innovation_diagnostics(recs, start=10)
    assert from_start == innovation_diagnostics(recs[10:])
    assert from_start["n"] == 12
    assert innovation_diagnostics(recs)["n"] == 22


def test_coverage_counts_abs_z_up_to_1_96_over_the_records_from_start():
    recs = _records(_ZS)
    # from bar 10: the five 1.9s and the two small values are inside, the five 1.97s outside
    assert innovation_diagnostics(recs, start=10)["coverage_95"] == 7 / 12
    # over all 22 the ten 5.0s are outside as well
    assert innovation_diagnostics(recs)["coverage_95"] == 7 / 22


def test_coverage_bound_of_1_96_is_inclusive_on_both_sides():
    recs = _records([1.96 if t % 2 == 0 else -1.96 for t in range(12)])
    assert innovation_diagnostics(recs)["coverage_95"] == 1.0
