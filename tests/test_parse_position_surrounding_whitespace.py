"""_parse_position salvages a lone number even when whitespace surrounds it.

The single-number tier is a fullmatch on the stripped reply. Every existing
case passes a bare token, so removing the strip left the suite green, while a
completion that ends in a newline (the ordinary shape of a model reply) would
become an unparseable hold: the decision silently stays the previous position.
Whitespace does not loosen the tier: two numbers, or nothing but whitespace,
still hold.
"""

from __future__ import annotations

import pytest

from app.services.agent_policy import _parse_position

FALLBACK = 0.2


@pytest.mark.parametrize(("raw", "position"), [
    pytest.param("0.5\n", 0.5, id="trailing-newline"),
    pytest.param("  0.3  ", 0.3, id="spaces-both-sides"),
    pytest.param("\t1\r\n", 1.0, id="tab-and-crlf"),
    pytest.param("\n0\n", 0.0, id="newlines-both-sides"),
])
def test_a_lone_number_wrapped_in_whitespace_is_salvaged(raw, position):
    assert _parse_position(raw, FALLBACK) == (position, "salvaged_single_number")


@pytest.mark.parametrize("raw", [
    pytest.param("0.5 0.6\n", id="two-numbers"),
    pytest.param("   \n", id="only-whitespace"),
])
def test_whitespace_does_not_loosen_the_single_number_tier(raw):
    assert _parse_position(raw, FALLBACK) == (FALLBACK, "unparseable_hold")
