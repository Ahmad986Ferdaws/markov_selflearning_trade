"""A JSON agent reply whose recognised position keys disagree holds.

`_parse_position` used to return at the first key of `_POS_KEYS` that was
present, so '{"position": 0.2, "weight": 0.9}' was a clean strict_json 0.2 and
'{"target": 0.7, "position": 0.1}' a clean 0.1: the winner was whichever name
came first in a tuple whose order nothing pinned. The prose path already holds
when two labelled values disagree; the JSON path now applies the same rule.
Every recognised key that is present is validated, clamped to [0, 1], and the
reply is a decision only when all of them give the same value.
"""

from __future__ import annotations

import pytest

from app.services.agent_policy import _parse_position

FALLBACK = 0.33
HOLD = (FALLBACK, "unparseable_hold")


@pytest.mark.parametrize("reply", [
    '{"position": 0.2, "weight": 0.9}',
    '{"weight": 0.9, "position": 0.2}',
    '{"target": 0.7, "position": 0.1}',
])
def test_two_recognised_keys_that_disagree_hold_the_previous_position(reply):
    assert _parse_position(reply, FALLBACK) == HOLD


def test_two_recognised_keys_that_agree_are_strict_json():
    assert _parse_position('{"position": 0.4, "target": 0.4}', FALLBACK) == (0.4, "strict_json")


def test_two_recognised_keys_that_agree_after_the_clamp_are_strict_json():
    assert _parse_position('{"position": 1.5, "target": 2}', FALLBACK) == (1.0, "strict_json")


def test_a_valid_key_beside_a_recognised_key_with_an_invalid_value_holds():
    # a recognised field with an invalid value is a failed decision
    assert _parse_position('{"position": 0.5, "weight": "high"}', FALLBACK) == HOLD


def test_a_single_recognised_key_beside_an_unrecognised_one_is_unchanged():
    assert _parse_position('{"position": 0.5, "reasoning": "x"}', FALLBACK) == (
        0.5, "strict_json")
