"""A JSON agent reply without a position key holds, whatever its text says.

Once a reply has parsed as a JSON object it is never mined for a labelled
number in its prose: a `reasoning` string that mentions "position: 0.9" is not
a decision. Removing the `return hold` after the key loop passed the whole
suite, and so did dropping re.DOTALL from the object search, which turns every
pretty-printed reply into a salvage or a hold. This file covers the JSON path
only; prose-only replies are pinned elsewhere.
"""

from __future__ import annotations

import pytest

from app.services.agent_policy import _parse_position

FALLBACK = 0.2


@pytest.mark.parametrize("reply", [
    '{"reasoning": "I would set position: 0.9"}',
    '{"note": "exposure to 0.8"}',
    '{"decision": {"position": 0.9}, "reasoning": "weight 0.9"}',
    "{}",
])
def test_a_json_object_without_a_position_key_holds_the_previous_position(reply):
    assert _parse_position(reply, FALLBACK) == (FALLBACK, "unparseable_hold")


def test_a_fenced_pretty_printed_multi_line_object_is_strict_json():
    reply = '```json\n{\n  "position": 0.7,\n  "reasoning": "x"\n}\n```'
    assert _parse_position(reply, FALLBACK) == (0.7, "strict_json")
