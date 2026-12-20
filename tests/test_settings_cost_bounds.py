"""FEE_PCT and SLIPPAGE_PCT are refused at load time when they cannot be a cost.

Settings used to accept any float: Settings(fee_pct=-1) loaded, and the legacy
paper ledger then divided the raw setting by 100 and applied a NEGATIVE fee
rate, so every simulated fill created money. The daily engine already refuses
the same values at call time ("cost percentages must be finite and
nonnegative"); the two paths now agree, and a bad .env fails at startup with a
message naming the variable.

Every Settings here is built with _env_file=None so a developer's local .env
cannot leak into the assertions, and both variables are cleared first.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings

FIELDS = ("fee_pct", "slippage_pct")
BAD = [-0.01, 100, float("nan"), float("inf"), float("-inf")]
GOOD = [0, 0.3, 99.9]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("FEE_PCT", "SLIPPAGE_PCT"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", BAD)
def test_an_impossible_cost_is_refused_when_passed_directly(field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: value})


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("raw", ["-0.01", "100", "nan", "inf", "-1"])
def test_an_impossible_cost_is_refused_when_it_comes_from_the_environment(monkeypatch, field, raw):
    monkeypatch.setenv(field.upper(), raw)
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", GOOD)
def test_a_cost_inside_the_range_loads(field, value):
    rates = {**dict.fromkeys(FIELDS, 0), field: value}      # the sum must stay below 100 too
    assert getattr(Settings(_env_file=None, **rates), field) == value


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("raw, expected", [("0", 0.0), ("0.3", 0.3), ("99.9", 99.9)])
def test_a_cost_inside_the_range_loads_from_the_environment(monkeypatch, field, raw, expected):
    for name in FIELDS:
        monkeypatch.setenv(name.upper(), "0")               # the sum must stay below 100 too
    monkeypatch.setenv(field.upper(), raw)
    assert getattr(Settings(_env_file=None), field) == expected


def test_only_the_offending_variable_is_named(monkeypatch):
    monkeypatch.setenv("FEE_PCT", "-1")
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)
    assert [error["loc"] for error in excinfo.value.errors()] == [("fee_pct",)]


def test_the_defaults_are_unchanged():
    settings = Settings(_env_file=None)
    assert (settings.fee_pct, settings.slippage_pct) == (0.3, 0.5)
    assert Settings.model_fields["fee_pct"].default == 0.3
    assert Settings.model_fields["slippage_pct"].default == 0.5
