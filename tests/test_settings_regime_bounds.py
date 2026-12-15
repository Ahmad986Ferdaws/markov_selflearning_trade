"""REGIME_WINDOW, REGIME_K and the absolute thresholds are bounded at load time.

The regime code refuses a window below 2, a negative or non-finite k, and (in
absolute mode) a bear threshold at or above the bull one. Settings loaded all of
them, so the legacy runner logged the same ValueError on every poll and
GET /runs/{id}/comparison answered 500. A bad .env now fails at startup with an
error naming the field. The threshold check sits on a field, not on the model: a
model-level error prints the whole input dict, which can hold ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings

ORDER = "REGIME_BEAR_THRESH must be below REGIME_BULL_THRESH in absolute mode"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("REGIME_WINDOW", "REGIME_K", "REGIME_MODE", "REGIME_BULL_THRESH", "REGIME_BEAR_THRESH"):
        monkeypatch.delenv(name, raising=False)


def _refused_fields(**values) -> list[tuple]:
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, **values)
    return [error["loc"] for error in excinfo.value.errors()]


@pytest.mark.parametrize("field, value", [
    ("regime_window", 1),
    ("regime_window", 0),
    ("regime_k", float("nan")),
    ("regime_k", -0.1),
    ("regime_k", float("inf")),
    ("regime_bull_thresh", float("nan")),
    ("regime_bear_thresh", float("-inf")),
])
def test_a_value_the_regime_code_rejects_is_refused_by_name(field, value):
    assert _refused_fields(**{field: value}) == [(field,)]


def test_a_bad_window_from_the_environment_is_refused(monkeypatch):
    monkeypatch.setenv("REGIME_WINDOW", "1")
    assert _refused_fields() == [("regime_window",)]


@pytest.mark.parametrize("thresholds", [
    {"regime_bull_thresh": -0.01, "regime_bear_thresh": 0.01},
    {"regime_bull_thresh": 0.01, "regime_bear_thresh": 0.01},       # equal leaves no sideways day
    {"regime_bull_thresh": -0.05},                                  # below the default bear of -0.02
])
def test_absolute_mode_refuses_a_bear_threshold_at_or_above_the_bull_one(thresholds):
    with pytest.raises(ValidationError, match=ORDER) as excinfo:
        Settings(_env_file=None, regime_mode="absolute", **thresholds)
    assert [error["loc"] for error in excinfo.value.errors()] == [("regime_bear_thresh",)]


def test_the_inverted_pair_loads_in_zscore_mode_where_it_is_inert():
    settings = Settings(_env_file=None, regime_mode="zscore",
                        regime_bull_thresh=-0.01, regime_bear_thresh=0.01)
    assert (settings.regime_bull_thresh, settings.regime_bear_thresh) == (-0.01, 0.01)


def test_the_inclusive_edges_and_an_ordered_absolute_pair_load():
    settings = Settings(_env_file=None, regime_window=2, regime_k=0, regime_mode="absolute",
                        regime_bull_thresh=0.001, regime_bear_thresh=-0.001)
    assert (settings.regime_window, settings.regime_k) == (2, 0)
    assert (settings.regime_bull_thresh, settings.regime_bear_thresh) == (0.001, -0.001)


def test_the_defaults_are_unchanged():
    settings = Settings(_env_file=None)
    assert (settings.regime_window, settings.regime_k) == (20, 0.5)
    assert (settings.regime_bull_thresh, settings.regime_bear_thresh) == (0.02, -0.02)


def test_the_error_does_not_print_the_api_key():
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, regime_window=1, regime_mode="absolute", regime_bull_thresh=-0.05,
                 anthropic_api_key="placeholder-key")
    assert len(excinfo.value.errors()) == 2
    assert "placeholder-key" not in str(excinfo.value)
