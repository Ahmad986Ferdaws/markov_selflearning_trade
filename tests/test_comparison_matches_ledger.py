"""The comparison replay and the paper ledger must book identical fills.

app/services/comparison.py:_simulate_strategy carries its own copy of the fill
math in app/services/ledger.py:apply_trade. Nothing tied the two together, so
either copy could drift. Here the same random intents at the same random prices
go through both, and the return, costs, trade count and guard count must agree.

Offline: an unsaved Run, unsaved Snapshot rows and a session that does nothing.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from app.config import Settings
from app.models.entities import Run, Snapshot, Trade
from app.schemas.trade import TradeIntent
from app.services import comparison
from app.services.ledger import apply_trade, portfolio_value
from app.services.regime import RegimeFeature

START = datetime(2024, 1, 1, tzinfo=UTC)
STARTING_CASH = 1000.0
FEATURE = RegimeFeature(state="sideways", p_next={"bull": 0.3, "bear": 0.2, "sideways": 0.5})


class _NoOpSession:
    """Just enough of a Session for apply_trade; nothing is stored."""

    def add(self, *_args, **_kwargs) -> None: ...

    def commit(self, *_args, **_kwargs) -> None: ...

    def refresh(self, *_args, **_kwargs) -> None: ...


def _random_day(rng: np.random.Generator) -> tuple[TradeIntent, float]:
    action = str(rng.choice(["BUY", "SELL", "HOLD"]))
    intent = TradeIntent(action=action, percentage=float(rng.uniform(0, 100)), symbol="X")
    return intent, float(rng.uniform(50, 150))


def _through_ledger(days: list[tuple[TradeIntent, float]], settings: Settings):
    run = Run(id=1, cash=STARTING_CASH, position_qty=0.0, avg_entry_price=0.0, realized_pnl=0.0)
    rows = [apply_trade(_NoOpSession(), run, intent, price, settings) for intent, price in days]
    return run, [row for row in rows if row is not None]


def _through_comparison(days: list[tuple[TradeIntent, float]], settings: Settings, monkeypatch):
    snapshots = [
        Snapshot(symbol="X", price=price, volume=1.0, source="test", payload_json=None,
                 created_at=START + timedelta(days=i))
        for i, (_, price) in enumerate(days)
    ]
    lookup = {snap.created_at.date(): FEATURE for snap in snapshots}
    intents = iter([intent for intent, _ in days])
    monkeypatch.setattr(comparison, "baseline_decision", lambda *_args, **_kwargs: next(intents))
    return comparison._simulate_strategy("baseline", snapshots, settings, False, lookup,
                                         starting_cash=STARTING_CASH)


def _was_guarded(row: Trade) -> bool:
    return bool(row.guard_note) or row.intent_action != row.enforced_action


@pytest.mark.parametrize("seed", range(20))
def test_random_intents_book_the_same_fills_in_the_ledger_and_the_comparison(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    days = [_random_day(rng) for _ in range(60)]
    settings = Settings(_env_file=None)

    run, rows = _through_ledger(days, settings)
    replay = _through_comparison(days, settings, monkeypatch)

    filled = [row for row in rows if row.enforced_action != "HOLD"]
    guarded = [row for row in rows if _was_guarded(row)]
    assert {row.enforced_action for row in filled} == {"BUY", "SELL"}   # both legs were exercised
    assert guarded
    ledger_return = portfolio_value(run, days[-1][1]) / STARTING_CASH - 1
    assert replay.total_return == pytest.approx(ledger_return, rel=0, abs=1e-9)
    assert replay.total_costs == pytest.approx(sum(row.fees_paid for row in rows), rel=0, abs=1e-9)
    assert replay.num_trades == len(filled)
    assert replay.guard_interventions == len(guarded)
