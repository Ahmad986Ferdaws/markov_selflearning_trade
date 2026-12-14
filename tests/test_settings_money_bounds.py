"""STARTING_CASH, MAX_ALLOCATION_PCT and LIQUIDITY_FLOOR_USD are refused at
load time when they are NaN, infinite or out of range.

Each used to accept any float, and each bad value silently disabled a guard:
a NaN max_allocation_pct let a BUY 100% through enforce_decision with no
guard note (`pct > max_pct` is False for NaN), a NaN liquidity floor let a $1
market pass, and a NaN or negative STARTING_CASH broke POST /runs or opened a
run with negative cash. A bad .env now fails at startup naming the variable.

Every Settings here is built with _env_file=None so a developer's local .env
cannot leak into the assertions, and the three variables are cleared first.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings

NAN = float("nan")
INF = float("inf")

BAD = [
    *[("starting_cash", v) for v in (NAN, INF, 0, -10)],
    *[("max_allocation_pct", v) for v in (NAN, INF, -INF, 0, -5, 100.01, 150)],
    *[("liquidity_floor_usd", v) for v in (NAN, INF, -1)],
]
GOOD = [
    ("starting_cash", 0.01), ("starting_cash", 1000.0),
    ("max_allocation_pct", 0.5), ("max_allocation_pct", 20.0), ("max_allocation_pct", 100),
    ("liquidity_floor_usd", 0), ("liquidity_floor_usd", 50000.0),
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("STARTING_CASH", "MAX_ALLOCATION_PCT", "LIQUIDITY_FLOOR_USD"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("field, value", BAD)
def test_an_impossible_money_setting_is_refused_when_passed_directly(field, value):
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None, **{field: value})


@pytest.mark.parametrize("field, raw", [
    ("starting_cash", "nan"),
    ("max_allocation_pct", "150"),
    ("liquidity_floor_usd", "nan"),
])
def test_an_impossible_money_setting_is_refused_when_it_comes_from_the_environment(monkeypatch, field, raw):
    monkeypatch.setenv(field.upper(), raw)
    with pytest.raises(ValidationError, match=field):
        Settings(_env_file=None)


@pytest.mark.parametrize("field, value", GOOD)
def test_a_money_setting_inside_the_range_loads(field, value):
    assert getattr(Settings(_env_file=None, **{field: value}), field) == value


def test_the_defaults_are_unchanged():
    settings = Settings(_env_file=None)
    assert (settings.starting_cash, settings.max_allocation_pct, settings.liquidity_floor_usd) == (
        1000.0, 20.0, 50000.0)
    assert Settings.model_fields["starting_cash"].default == 1000.0
    assert Settings.model_fields["max_allocation_pct"].default == 20.0
    assert Settings.model_fields["liquidity_floor_usd"].default == 50000.0
