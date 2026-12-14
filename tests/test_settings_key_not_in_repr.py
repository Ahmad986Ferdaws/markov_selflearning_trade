"""ANTHROPIC_API_KEY never appears in Settings' repr or str.

Settings objects show up in pytest assertion diffs, --showlocals tracebacks
and any debug log of the config; the project rule is that keys come from the
environment only and are never echoed. The field stays a plain str, so every
`settings.anthropic_api_key` read is unchanged.
"""

from __future__ import annotations

from app.config import Settings

PLACEHOLDER = "sk-ant-offline-placeholder"


def test_the_key_is_not_in_repr_or_str():
    settings = Settings(_env_file=None, anthropic_api_key=PLACEHOLDER)
    assert PLACEHOLDER not in repr(settings)
    assert PLACEHOLDER not in str(settings)


def test_the_key_is_still_readable_as_a_plain_string():
    settings = Settings(_env_file=None, anthropic_api_key=PLACEHOLDER)
    assert settings.anthropic_api_key == PLACEHOLDER


def test_the_key_still_defaults_to_empty():
    assert Settings.model_fields["anthropic_api_key"].default == ""
