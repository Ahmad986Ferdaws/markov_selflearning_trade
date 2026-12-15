"""FEE_PCT + SLIPPAGE_PCT of 100 percent or more is refused when settings load.

Each rate was bounded on its own, so FEE_PCT=60 with SLIPPAGE_PCT=60 loaded.
The legacy ledger then filled a sell at a NEGATIVE price and cash went below
zero. The daily engine already refuses the pair ("combined one-way cost must be
below 100 percent"); settings now agree. The check sits on the slippage_pct
field, not on the model: a model-level error prints the whole input dict, which
can hold ANTHROPIC_API_KEY.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import Settings

MESSAGE = "FEE_PCT \\+ SLIPPAGE_PCT must be below 100 percent"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("FEE_PCT", "SLIPPAGE_PCT"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("rates", [
    {"fee_pct": 60, "slippage_pct": 60},
    {"fee_pct": 50, "slippage_pct": 50},        # exactly 100: the sell fills at zero
    {"fee_pct": 99.7},                          # plus the default slippage of 0.5
])
def test_a_combined_cost_of_100_percent_or_more_is_refused(rates):
    with pytest.raises(ValidationError, match=MESSAGE) as excinfo:
        Settings(_env_file=None, **rates)
    assert [error["loc"] for error in excinfo.value.errors()] == [("slippage_pct",)]


def test_the_pair_is_refused_when_it_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("FEE_PCT", "60")
    monkeypatch.setenv("SLIPPAGE_PCT", "60")
    with pytest.raises(ValidationError, match=MESSAGE):
        Settings(_env_file=None)


def test_a_combined_cost_just_below_100_percent_loads():
    settings = Settings(_env_file=None, fee_pct=99.7, slippage_pct=0.2)
    assert (settings.fee_pct, settings.slippage_pct) == (99.7, 0.2)


def test_the_default_costs_load():
    settings = Settings(_env_file=None)
    assert (settings.fee_pct, settings.slippage_pct) == (0.3, 0.5)


def test_a_refused_fee_is_reported_alone():
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, fee_pct=100, slippage_pct=60)
    assert [error["loc"] for error in excinfo.value.errors()] == [("fee_pct",)]


def test_the_error_does_not_print_the_api_key():
    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None, fee_pct=60, slippage_pct=60, anthropic_api_key="placeholder-key")
    assert "placeholder-key" not in str(excinfo.value)
