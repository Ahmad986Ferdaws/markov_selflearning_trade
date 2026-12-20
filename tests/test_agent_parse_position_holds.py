"""_parse_position holds on replies that carry no usable position.

A bare number outside [0, 1] is not clamped (that is only for a labeled or JSON
value), an infinite or too-large number is refused, and a reply that is not
text at all is refused. The ends of the range, 0 and 1, are valid answers.
"""

from __future__ import annotations

import pytest

from app.services.agent_policy import _parse_position

FALLBACK = 0.3


@pytest.mark.parametrize("raw", [
    pytest.param("1.5", id="bare-above-one"),
    pytest.param("-0.2", id="bare-below-zero"),
    pytest.param("position: 1e999", id="labeled-infinity"),
    pytest.param('{"position": 1' + "0" * 400 + "}", id="json-int-too-large-for-a-float"),
    pytest.param(None, id="none"),
    pytest.param(42, id="a-number-not-text"),
])
def test_an_unusable_reply_holds_the_previous_position(raw):
    assert _parse_position(raw, FALLBACK) == (FALLBACK, "unparseable_hold")


@pytest.mark.parametrize(("raw", "position"), [("0", 0.0), ("1", 1.0)])
def test_the_ends_of_the_range_are_salvaged_from_a_bare_number(raw, position):
    assert _parse_position(raw, FALLBACK) == (position, "salvaged_single_number")
