"""Pins for the SHORT side of kalman.strategy.StateMachine.

Every exit test in tests/test_state_machine_exit_precedence.py enters long, so
the short side was only ever asserted at entry. A short trade must behave as a
long one does: the hold target stays SHORT_RESIDUAL, the holding clock starts
at 0 on entry (so max-holding fires on the same bar count), the stop and the
exit band are symmetric in z, the cooldown after a short exit blocks the next
entry for the same number of bars, and a gate flattens it.
"""

from __future__ import annotations

import pytest

from kalman.strategy import Position, StateMachine, StrategyConfig


def _sm(**overrides) -> StateMachine:
    base = dict(entry_z=2.0, exit_z=0.5, stop_z=4.0, warmup=0, cooldown=0, max_holding=0)
    return StateMachine(StrategyConfig(**{**base, **overrides}))


def _enter_short(sm: StateMachine, t: int = 0) -> None:
    d = sm.decide(t, 2.5, 1.0)
    assert d.target is Position.SHORT_RESIDUAL and d.reason == "enter-short-residual"
    assert not d.gated
    assert sm.bars_held == 0


def test_a_short_entry_targets_short_residual_and_starts_the_holding_clock_at_zero():
    sm = _sm()
    d = sm.decide(0, 2.5, 1.0)
    assert d.target is Position.SHORT_RESIDUAL
    assert d.reason == "enter-short-residual"
    assert d.gated is False
    assert sm.pos is Position.SHORT_RESIDUAL
    assert sm.bars_held == 0


def test_a_held_short_keeps_its_target_and_hits_max_holding_on_the_same_bar_as_a_long():
    sm = _sm(max_holding=3)
    _enter_short(sm)

    d = sm.decide(1, 1.0, 1.0)
    assert d.target is Position.SHORT_RESIDUAL and d.reason == "hold"   # not LONG
    assert sm.bars_held == 1
    d = sm.decide(2, 1.0, 1.0)
    assert d.target is Position.SHORT_RESIDUAL and d.reason == "hold"
    assert sm.bars_held == 2

    d = sm.decide(3, 1.0, 1.0)                       # bars_held reaches 3 here
    assert d.target is Position.FLAT and d.reason == "max-holding" and not d.gated
    assert sm.pos is Position.FLAT and sm.bars_held == 0


@pytest.mark.parametrize("z", [4.0, -4.0])
def test_a_short_is_stopped_out_at_stop_z_on_either_side(z):
    sm = _sm()
    _enter_short(sm)
    d = sm.decide(1, z, 1.0)
    assert d.target is Position.FLAT and d.reason == "emergency-stop"
    assert sm.pos is Position.FLAT


@pytest.mark.parametrize("z", [0.5, -0.5, 0.0])
def test_a_short_exits_inside_the_exit_band_on_either_side(z):
    sm = _sm()
    _enter_short(sm)
    d = sm.decide(1, z, 1.0)
    assert d.target is Position.FLAT and d.reason == "exit-band"
    assert sm.pos is Position.FLAT


def test_cooldown_after_a_short_exit_blocks_the_next_entry_for_its_full_length():
    sm = _sm(cooldown=2)
    _enter_short(sm)
    assert sm.decide(1, 0.0, 1.0).reason == "exit-band"
    reasons = [sm.decide(t, -3.0, 1.0).reason for t in (2, 3, 4)]
    assert reasons == ["cooldown", "cooldown", "enter-long-residual"]
    assert sm.pos is Position.LONG_RESIDUAL


def test_a_health_gate_flattens_a_short_position():
    sm = _sm()
    _enter_short(sm)
    d = sm.decide(1, 1.0, 1.0, healthy=False)
    assert d.target is Position.FLAT
    assert d.reason == "gate:health"
    assert d.gated is True
    assert sm.pos is Position.FLAT
