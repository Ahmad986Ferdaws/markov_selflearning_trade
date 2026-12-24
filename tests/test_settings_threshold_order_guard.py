"""In absolute mode a refused bull threshold or mode is reported alone.

The order check on REGIME_BEAR_THRESH (app/config.py) reads the bull threshold
and the mode from the fields validated before it and skips itself when either
was refused. tests/test_settings_regime_bounds.py refuses a bad bull threshold
only in zscore mode, where the mode test short-circuits first, so the
`bull is not None` guard was never exercised: without it a refused bull
threshold in absolute mode raises a TypeError out of Settings(), which the
CLIs would print as a traceback instead of one line.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings, settings_error_text


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("REGIME_WINDOW", "REGIME_K", "REGIME_MODE", "REGIME_BULL_THRESH",
                 "REGIME_BEAR_THRESH", "FEE_PCT", "SLIPPAGE_PCT"):
        monkeypatch.delenv(name, raising=False)


def _refusal(**values) -> ValidationError:
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, **values)
    return excinfo.value


def _refused_fields(**values) -> list[tuple]:
    return [error["loc"] for error in _refusal(**values).errors()]


def test_a_non_finite_bull_threshold_in_absolute_mode_is_the_only_error():
    assert _refused_fields(regime_mode="absolute",
                           regime_bull_thresh=float("nan")) == [("regime_bull_thresh",)]


def test_an_unparseable_bull_threshold_in_absolute_mode_is_the_only_error():
    assert _refused_fields(regime_mode="absolute", regime_bull_thresh="abc",
                           regime_bear_thresh=5) == [("regime_bull_thresh",)]


def test_a_misspelt_mode_is_the_only_error_even_with_inverted_thresholds():
    assert _refused_fields(regime_mode="absolut", regime_bull_thresh=-1,
                           regime_bear_thresh=1) == [("regime_mode",)]


def test_the_refused_bull_threshold_reads_as_one_line_naming_the_variable():
    error = _refusal(regime_mode="absolute", regime_bull_thresh=float("nan"))
    assert settings_error_text(error) == "REGIME_BULL_THRESH: Input should be a finite number"
