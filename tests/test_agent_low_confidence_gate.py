"""Gate 6 of evaluate() (app/services/evaluation.py): when a policy named
'agent' is present and at least 25% of test-day forecasts put their most-likely
next regime below 1/3 + 0.15, a caveat is appended saying the agent acted on
low-confidence forecasts. Like every honesty gate it only appends — the agent
row is never dropped — and it keys on the literal policy name.

Offline and deterministic: a seeded random walk, and the walk-forward's
incremental transition counter monkeypatched to return a uniform row, so every
forecast is exactly 1/3.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

import app.services.evaluation as evaluation
from app.services.evaluation import evaluate, policy_regime_baseline

GATE_PREFIX = ("Agent acted on low-confidence forecasts on 100% of test days "
               "(most-likely next regime below 48%)")


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, 400)))
    return pd.DataFrame({"Close": closes}, index=pd.bdate_range("2019-01-01", periods=400))


def _half_long_agent(ctx) -> float:
    return 0.5


def _uniform_row(self, idx: int) -> np.ndarray:
    return np.full(3, 1 / 3)


def _gate_hits(report) -> list[str]:
    return [w for w in report.warnings if w.startswith("Agent acted")]


def test_uniform_forecasts_trip_gate_6_once_and_keep_the_agent_row(monkeypatch):
    monkeypatch.setattr(evaluation._TransitionCounter, "row", _uniform_row)

    rep = evaluate(_frame(), policies={"agent": _half_long_agent, "baseline": policy_regime_baseline})

    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith(GATE_PREFIX)
    assert hits[0].endswith("(a valid, honest finding).")
    assert [p.name for p in rep.policies] == ["agent", "baseline"]     # appended, never dropped


def test_gate_6_keys_on_the_literal_policy_name_agent(monkeypatch):
    monkeypatch.setattr(evaluation._TransitionCounter, "row", _uniform_row)

    rep = evaluate(_frame(), policies={"llm": _half_long_agent, "baseline": policy_regime_baseline})

    assert _gate_hits(rep) == []


def test_the_real_estimator_does_not_trip_gate_6_on_this_data():
    rep = evaluate(_frame(), policies={"agent": _half_long_agent, "baseline": policy_regime_baseline})

    assert _gate_hits(rep) == []
    assert rep.accuracy.n == 119


# --- the two comparisons of the gate, at equality --------------------------------
CONFIDENT = np.array([0.9, 0.05, 0.05])


def _evaluate_with_test_forecasts(monkeypatch, forecasts: list[np.ndarray]):
    """Run evaluate() with the held-out walk's forecasts replaced by `forecasts`.

    Only the held-out call passes `policies`; the train-side selection walks pass
    through untouched. Every per-day list is cut to the same length so the
    metrics downstream still zip evenly.
    """
    real_walk_forward = evaluation._walk_forward
    n = len(forecasts)

    def wrapped(returns, states, start, end, fee_pct, slippage_pct, policies=None):
        wf = real_walk_forward(returns, states, start, end, fee_pct, slippage_pct, policies=policies)
        if policies is None:           # a train-side selection walk
            return wf
        assert len(wf["pred_probs"]) >= n
        wf["pred_probs"] = list(forecasts)
        for key in ("actual_idx", "cur_idx", "market_rets"):
            wf[key] = wf[key][:n]
        wf["positions"] = {name: pos[:n] for name, pos in wf["positions"].items()}
        return wf

    with monkeypatch.context() as patch:           # undone on return: calls never nest
        patch.setattr(evaluation, "_walk_forward", wrapped)
        return evaluate(_frame(), policies={"agent": _half_long_agent, "baseline": policy_regime_baseline})


def test_exactly_a_quarter_of_low_confidence_days_trips_gate_6_and_one_fewer_does_not(monkeypatch):
    uniform = np.full(3, 1 / 3)

    rep = _evaluate_with_test_forecasts(monkeypatch, [uniform] * 2 + [CONFIDENT] * 6)
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert hits[0].startswith("Agent acted on low-confidence forecasts on 25% of test days")
    assert rep.accuracy.n == 8

    rep = _evaluate_with_test_forecasts(monkeypatch, [uniform] * 1 + [CONFIDENT] * 7)
    assert _gate_hits(rep) == []                     # 12.5% of days: below the quarter


def test_a_forecast_exactly_at_the_confidence_floor_is_not_low_confidence(monkeypatch):
    floor = 1.0 / 3 + 0.15                           # computed as evaluate() computes it

    def forecast(c: float) -> np.ndarray:
        return np.array([c, (1 - c) / 2, (1 - c) / 2])

    rep = _evaluate_with_test_forecasts(monkeypatch, [forecast(floor)] * 8)
    assert _gate_hits(rep) == []                     # strict <: at the floor is confident enough

    rep = _evaluate_with_test_forecasts(monkeypatch, [forecast(math.nextafter(floor, 0.0))] * 8)
    hits = _gate_hits(rep)
    assert len(hits) == 1
    assert "on 100% of test days" in hits[0]
