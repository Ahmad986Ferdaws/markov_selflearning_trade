"""The legacy agent parses a pretty-printed, multi-line JSON decision.

parse_decision (app/services/agent.py) finds the JSON object in a reply with
a regular expression that needs re.DOTALL to span lines. Models usually
pretty-print JSON, and every existing fixture was a single line, so dropping
the flag passed the whole suite while every such reply would fail to parse and
cost a JSON-repair request against AGENT_MAX_CALLS before holding. No client
is built.
"""

from __future__ import annotations

import pytest

from app.services.agent import parse_decision


def test_a_fenced_and_indented_reply_is_parsed():
    reply = '```json\n{\n  "action": "BUY",\n  "percentage": 10,\n  "reasoning": "r"\n}\n```'

    decision = parse_decision(reply)

    assert decision.action == "BUY"
    assert decision.percentage == pytest.approx(10.0)
    assert decision.reasoning == "r"


def test_an_object_split_over_lines_inside_prose_is_parsed():
    reply = 'Here you go:\n{"action": "SELL",\n "percentage": 50}\nThanks'

    decision = parse_decision(reply)

    assert decision.action == "SELL"
    assert decision.percentage == pytest.approx(50.0)
