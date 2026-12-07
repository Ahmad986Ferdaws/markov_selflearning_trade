"""Pins the five gate reason strings of the strategy state machine and the
order they are evaluated in.

The module docstring of kalman/strategy.py and docs/20-kalman-pairs.md list
the gates by these exact names. Every call below after the first leaves all
the LATER gates tripped as well (extreme beta, unhealthy), so the reason that
comes back shows which check runs first.
"""

from __future__ import annotations

from kalman.strategy import Position, StateMachine, StrategyConfig


def test_gate_reasons_and_their_precedence():
    sm = StateMachine(StrategyConfig(warmup=1))
    decisions = [
        sm.decide(0, None, 99.0, healthy=False),           # every gate tripped
        sm.decide(1, None, 99.0, healthy=False),           # warm-up elapsed
        sm.decide(2, float("nan"), 99.0, healthy=False),   # z present, not finite
        sm.decide(3, 3.0, 99.0, healthy=False),            # z valid, beta extreme
        sm.decide(4, 3.0, 1.0, healthy=False),             # only health left
    ]
    assert [d.reason for d in decisions] == [
        "gate:warmup",
        "gate:stale-data",
        "gate:invalid-signal",
        "gate:extreme-beta",
        "gate:health",
    ]
    assert all(d.gated is True for d in decisions)
    assert all(d.target is Position.FLAT for d in decisions)
