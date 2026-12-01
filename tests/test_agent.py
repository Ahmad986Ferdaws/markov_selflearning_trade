import json

import pytest
from pydantic import ValidationError

from app.services.agent import parse_decision


def test_parse_decision_raw_json():
    raw = '{"action": "HOLD", "percentage": 0, "reasoning": "wait"}'
    d = parse_decision(raw)
    assert d.action == "HOLD"


def test_parse_decision_strips_fences():
    raw = '```json\n{"action": "BUY", "percentage": 10, "reasoning": "bull"}\n```'
    d = parse_decision(raw)
    assert d.action == "BUY"
    assert d.percentage == 10


def test_parse_text_that_is_not_json_raises_a_json_decode_error():
    with pytest.raises(json.JSONDecodeError):
        parse_decision("not json")


def test_parse_valid_json_with_an_unknown_action_raises_a_validation_error():
    with pytest.raises(ValidationError, match="action"):
        parse_decision('{"action": "FLY", "percentage": 1, "reasoning": "x"}')


def test_parse_valid_json_with_a_percentage_above_100_raises_a_validation_error():
    with pytest.raises(ValidationError, match="percentage"):
        parse_decision('{"action": "BUY", "percentage": 101, "reasoning": "x"}')
