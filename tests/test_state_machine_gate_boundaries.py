"""Pins for the safety gates at the top of kalman.strategy.StateMachine.decide:
the first tradable bar after warm-up, the inclusive beta bounds, the distinct
gate reasons, and the order the gates are checked in.

tests/test_state_machine_exit_precedence.py pins exits and entries, and
tests/test_kalman_research.py::test_state_machine_hysteresis_and_gates touches
each gate with a far-off value (beta 99, warmup 5 of 5); this file pins the
equalities. StrategyConfig validation lives in
tests/test_strategy_config_equalities.py and is not repeated here.
"""

from __future__ import annotations

import math

import pytest

from kalman.strategy import Position, StateMachine, StrategyConfig


def _sm(**overrides) -> StateMachine:
    return StateMachine(StrategyConfig(**{"warmup": 0, "cooldown": 0, **overrides}))


def test_the_first_tradable_decision_is_observation_warmup_plus_one():
    sm = _sm(warmup=3)
    reasons = [sm.decide(t, -3.0, 1.0).reason for t in range(5)]
    assert reasons == ["gate:warmup", "gate:warmup", "gate:warmup",
                       "enter-long-residual", "hold"]


def test_stale_bars_count_toward_warmup():
    sm = _sm(warmup=3)
    reasons = [sm.decide(t, z, 1.0).reason for t, z in enumerate([None, None, None, -3.0])]
    assert reasons == ["gate:warmup", "gate:warmup", "gate:warmup", "enter-long-residual"]


@pytest.mark.parametrize("beta", [5.0, -5.0])
def test_beta_exactly_at_a_default_bound_still_enters(beta):
    d = _sm().decide(0, -3.0, beta)
    assert d.target is Position.LONG_RESIDUAL and d.reason == "enter-long-residual"
    assert not d.gated


@pytest.mark.parametrize("beta", [math.nextafter(5.0, 6.0), float("nan")])
def test_beta_one_ulp_past_the_bound_or_nan_trips_the_circuit_breaker(beta):
    d = _sm().decide(0, -3.0, beta)
    assert d.target is Position.FLAT and d.reason == "gate:extreme-beta" and d.gated


@pytest.mark.parametrize("z, reason", [(float("nan"), "gate:invalid-signal"),
                                       ("2", "gate:invalid-signal"),
                                       (None, "gate:stale-data")])
def test_invalid_and_stale_signals_report_distinct_reasons(z, reason):
    d = _sm().decide(0, z, 1.0)
    assert d.target is Position.FLAT and d.reason == reason and d.gated


def test_warmup_is_reported_first_when_several_gates_apply_to_one_bar():
    # inside warm-up AND stale AND unhealthy: the warm-up gate is checked first
    d = _sm(warmup=1).decide(0, None, 1.0, healthy=False)
    assert d.target is Position.FLAT and d.reason == "gate:warmup" and d.gated
