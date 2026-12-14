"""AGENT_MAX_CALLS is refused at load time when it is negative.

Settings used to accept any int: AGENT_MAX_CALLS=-1 loaded, and every budget
check (`calls < agent_max_calls`) then quietly behaved as a ceiling of zero, so
a typo silenced the agent without a word. Zero stays legal: it is the
documented way to allow no live call at all.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("AGENT_MAX_CALLS", raising=False)


@pytest.mark.parametrize("value", [-1, -64])
def test_a_negative_ceiling_is_refused(value):
    with pytest.raises(ValidationError, match="agent_max_calls"):
        Settings(_env_file=None, agent_max_calls=value)


def test_a_negative_ceiling_from_the_environment_is_refused(monkeypatch):
    monkeypatch.setenv("AGENT_MAX_CALLS", "-1")
    with pytest.raises(ValidationError, match="agent_max_calls"):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", [0, 1, 64])
def test_zero_and_positive_ceilings_load(value):
    assert Settings(_env_file=None, agent_max_calls=value).agent_max_calls == value


def test_the_default_ceiling_is_unchanged():
    assert Settings.model_fields["agent_max_calls"].default == 64
    assert Settings(_env_file=None).agent_max_calls == 64
