"""The regime functions' keyword defaults are the Settings defaults.

regime-cli passes Settings values explicitly, but direct callers (tests,
notebooks, the replay's regime_feature) rely on the function defaults. If a
literal in app/services/regime.py drifts from app/config.py, those callers
silently change behaviour with no failing test. These assertions tie every
regime default to the Settings field it mirrors.

evaluate() is deliberately left out: its grid_k default differs from
Settings today and is a separate fix.
"""

import inspect

import pytest

from app.config import Settings
from app.services.regime import (
    define_states,
    label_state,
    regime_feature,
    run_phase0_report,
    walk_forward_backtest,
)

F = Settings.model_fields

REGIME_PARAMS = {
    "window": "regime_window",
    "k": "regime_k",
    "bull_thresh": "regime_bull_thresh",
    "bear_thresh": "regime_bear_thresh",
}


def _default(func, name):
    return inspect.signature(func).parameters[name].default


def test_label_state_k_default_matches_settings():
    assert _default(label_state, "k") == F["regime_k"].default


@pytest.mark.parametrize("func", [define_states, regime_feature, walk_forward_backtest])
@pytest.mark.parametrize("param", sorted(REGIME_PARAMS))
def test_regime_window_k_and_thresholds_default_to_settings(func, param):
    assert _default(func, param) == F[REGIME_PARAMS[param]].default


@pytest.mark.parametrize("param", sorted(REGIME_PARAMS))
def test_run_phase0_report_regime_defaults_match_settings(param):
    assert _default(run_phase0_report, param) == F[REGIME_PARAMS[param]].default


def test_run_phase0_report_symbol_and_cost_defaults_match_settings():
    assert _default(run_phase0_report, "symbol") == F["regime_symbol"].default
    assert _default(run_phase0_report, "fee_pct") == F["fee_pct"].default
    assert _default(run_phase0_report, "slippage_pct") == F["slippage_pct"].default


def test_walk_forward_backtest_cost_defaults_are_the_deliberate_no_cost_run():
    # Not the Settings costs on purpose: a bare walk_forward_backtest call is the
    # frictionless baseline; run_phase0_report passes the Settings costs explicitly.
    assert _default(walk_forward_backtest, "fee_pct") == 0.0
    assert _default(walk_forward_backtest, "slippage_pct") == 0.0
