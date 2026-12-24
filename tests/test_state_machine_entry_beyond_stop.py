"""The emergency stop is an exit rule only: a flat machine still enters beyond it.

A flat machine enters on any |z| >= entry_z, including |z| >= stop_z; the stop
is first checked on the next bar. A signal that stays beyond the stop is a
one-bar round trip. The published walk-forward was produced with this rule, so
it is pinned here as it is, not changed.
"""

from __future__ import annotations

from kalman.strategy import Position, StateMachine, StrategyConfig


def _machine(**overrides) -> StateMachine:
    return StateMachine(StrategyConfig(warmup=0, **overrides))


def test_a_flat_machine_enters_short_beyond_the_stop_and_is_stopped_on_the_next_bar():
    machine = _machine()
    assert machine.cfg.stop_z == 4.0

    entry = machine.decide(0, 4.5, 1.0)
    assert (entry.target, entry.reason, entry.gated) == (
        Position.SHORT_RESIDUAL, "enter-short-residual", False)

    stop = machine.decide(1, 4.2, 1.0)
    assert (stop.target, stop.reason) == (Position.FLAT, "emergency-stop")
    assert machine.pos is Position.FLAT
    assert machine.cooldown_left == 5


def test_an_entry_exactly_at_the_stop_is_still_an_entry():
    entry = _machine().decide(0, 4.0, 1.0)
    assert (entry.target, entry.reason) == (Position.SHORT_RESIDUAL, "enter-short-residual")


def test_a_long_entry_far_beyond_the_stop_holds_once_the_signal_is_back_inside_it():
    machine = _machine()
    entry = machine.decide(0, -9.0, 1.0)
    assert (entry.target, entry.reason) == (Position.LONG_RESIDUAL, "enter-long-residual")

    held = machine.decide(1, -3.9, 1.0)
    assert (held.target, held.reason) == (Position.LONG_RESIDUAL, "hold")


def test_without_a_cooldown_a_signal_that_stays_beyond_the_stop_re_enters_at_once():
    machine = _machine(cooldown=0)
    reasons = [machine.decide(t, z, 1.0).reason for t, z in enumerate([4.5, 4.2, 4.2])]
    assert reasons == ["enter-short-residual", "emergency-stop", "enter-short-residual"]
    assert machine.pos is Position.SHORT_RESIDUAL
