"""The comparison's agent leg fills the percentage the agent asked for.

_simulate_strategy (app/services/comparison.py) builds the agent leg's
TradeIntent with `percentage=decision.percentage`. Every other test whose
agent leg runs uses a HOLD reply, counts provider calls or replays the
baseline leg, so sizing every agent order at 100% (clamped to the 20% buy cap,
and closing the whole position on any SELL) went unnoticed: the agent column
and the headline would be numbers the agent never chose.

Offline: Snapshot rows are built in memory (no database), the regime lookup is
handed in, and agent_service.get_agent_decision_sync is a scripted fake, so no
anthropic module or network is involved. Default costs: fee 0.3% + slippage
0.5% = 0.8% per side.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.config import Settings
from app.models.entities import Snapshot
from app.schemas.agent import AgentDecision
from app.services import comparison as comparison_module
from app.services.comparison import _simulate_strategy
from app.services.regime import RegimeFeature

START = datetime(2024, 1, 2, 12, 0, 0, tzinfo=UTC)
SIDEWAYS = RegimeFeature(state="sideways", p_next={"bull": 0.2, "bear": 0.2, "sideways": 0.6})
PRICE = 100.0
CASH = 1000.0
COST_RATE = 0.008


def _snapshots(count: int) -> list[Snapshot]:
    return [Snapshot(run_id=1, symbol="BTC-USD", price=PRICE, volume=1.0, source="test",
                     created_at=START + timedelta(seconds=i))
            for i in range(count)]


def _replay_agent_leg(monkeypatch, replies: list[tuple[str, float]]):
    script = iter(replies)

    def fake_decision(metrics, feat, symbol, settings, *args, **kwargs) -> AgentDecision:
        action, percentage = next(script)
        return AgentDecision(action=action, percentage=percentage, reasoning="scripted")

    monkeypatch.setattr(comparison_module.agent_service, "get_agent_decision_sync", fake_decision)
    settings = Settings(_env_file=None, allow_legacy_agent_api=True, anthropic_api_key="k")
    assert (settings.fee_pct + settings.slippage_pct) / 100.0 == pytest.approx(COST_RATE)
    metrics = _simulate_strategy("agent", _snapshots(len(replies)), settings, True,
                                 {START.date(): SIDEWAYS}, starting_cash=CASH)
    assert next(script, None) is None           # every scripted reply was asked for
    return metrics


def test_a_ten_percent_buy_is_filled_at_ten_percent_of_cash(monkeypatch):
    metrics = _replay_agent_leg(monkeypatch, [("BUY", 10.0)])

    cost = 100.0 - 100.0 / 1.008                # 100 notional, bought at 100.8
    assert metrics.num_trades == 1
    assert metrics.guard_interventions == 0
    assert metrics.total_costs == pytest.approx(cost)
    assert metrics.total_return == pytest.approx(-cost / CASH)


def test_a_quarter_sell_closes_a_quarter_of_the_position(monkeypatch):
    metrics = _replay_agent_leg(monkeypatch, [("BUY", 20.0), ("SELL", 25.0)])

    qty = 200.0 / 100.8                         # 200 notional, bought at 100.8
    assert metrics.num_trades == 2
    assert metrics.num_closes == 1
    assert metrics.guard_interventions == 0
    assert metrics.total_costs == pytest.approx(
        (200.0 - qty * PRICE) + 0.25 * qty * PRICE * COST_RATE)
