"""A labelled prose position outside [0, 1] is clamped, never passed through.

The JSON tier's clamp is pinned and the bare-number tier refuses out-of-range
values, but every labelled prose case in the suite was already inside [0, 1]:
widening `min(1.0, pos)` in the labelled branch passed the whole suite, so a
reply "position: 1.5" could have become a 150% exposure. Values below were
produced by the current code. Pins current behaviour (clamp, not hold).
"""

from __future__ import annotations

import pytest

from app.services.agent_policy import _parse_position

FALLBACK = 0.3

CASES = [
    ("position: 1.5", 1.0),
    ("exposure to 7", 1.0),
    ("weight: 2e0", 1.0),
    ("Position = 1.0000001", 1.0),
    ("position: -0.2", 0.0),
    ("position: 1", 1.0),           # the in-range edges keep their value
    ("position: 0", 0.0),
]


@pytest.mark.parametrize(("reply", "expected"), CASES)
def test_a_labelled_prose_position_is_clamped_into_the_unit_interval(reply, expected):
    assert _parse_position(reply, FALLBACK) == (expected, "salvaged_labeled")


def test_no_labelled_reply_in_the_table_yields_a_position_outside_zero_to_one():
    positions = [_parse_position(reply, FALLBACK)[0] for reply, _ in CASES]
    assert all(0.0 <= p <= 1.0 for p in positions)
    assert FALLBACK not in positions            # clamped, not held
