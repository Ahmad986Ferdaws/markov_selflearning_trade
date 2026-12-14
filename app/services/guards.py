"""Hardcoded risk guards — agent cannot override."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.config import Settings
from app.schemas.trade import TradeIntent


@dataclass
class EnforcedDecision:
    action: str
    percentage: float
    guard_note: str | None = None


def enforce_decision(
    intent: TradeIntent,
    cash: float,
    position_qty: float,
    price: float,
    liquidity_usd: float | None,
    settings: Settings,
) -> EnforcedDecision:
    """Clamp or reject intent per docs/03-risk-guards.md."""
    action = intent.action
    pct = intent.percentage
    notes: list[str] = []

    if action == "HOLD" or pct <= 0:
        return EnforcedDecision(action="HOLD", percentage=0.0, guard_note=None)

    # A price that is not a positive, finite number cannot be traded on: a
    # negative one books a short in the ledger and 0.0 divides by zero.
    if not math.isfinite(price) or price <= 0:
        return EnforcedDecision(
            action="HOLD", percentage=0.0, guard_note=f"reject {action}: invalid price {price}"
        )

    # A corrupt run row (NaN/inf cash or position) slips past the `<= 0`
    # checks below, since NaN compares False, and would poison the ledger.
    if not math.isfinite(cash) or not math.isfinite(position_qty):
        return EnforcedDecision(
            action="HOLD",
            percentage=0.0,
            guard_note=f"reject {action}: invalid account state cash={cash} position={position_qty}",
        )

    # HONESTY NOTE: this floor fires only when the caller supplies a liquidity
    # figure. The yfinance provider produces none, so in the shipped pipeline
    # liquidity_usd is always None and this guard has never fired — it is a
    # hook for providers that report liquidity, not an active protection.
    # Fail closed on a figure that is not a number: NaN compares False against
    # the floor, and +inf is not a measurement.
    if liquidity_usd is not None and (
        not math.isfinite(liquidity_usd) or liquidity_usd < settings.liquidity_floor_usd
    ):
        return EnforcedDecision(
            action="HOLD",
            percentage=0.0,
            guard_note=(
                f"liquidity {liquidity_usd:.2f} < floor {settings.liquidity_floor_usd:.2f}"
                if math.isfinite(liquidity_usd)
                else f"liquidity {liquidity_usd} is not a finite number"
            ),
        )

    if action == "BUY":
        # Allocation cap applies to BUY only: it limits cash committed per order.
        # SELL percentage is "% of existing position to exit" and must be able to
        # reach 100% so positions can fully close.
        # SCOPE NOTE: this bounds a SINGLE order against *current cash*, not
        # total exposure — repeated capped buys still converge to fully
        # invested (0.85^n cash after n polls at 15%). It is a per-order
        # throttle, exactly as docs/03 defines it, not a portfolio cap.
        max_pct = settings.max_allocation_pct
        if pct > max_pct:
            notes.append(f"allocation clamped {pct:.1f}% -> {max_pct:.1f}%")
            pct = max_pct
        notional = cash * (pct / 100.0)
        if notional <= 0 or cash <= 0:
            return EnforcedDecision(
                action="HOLD",
                percentage=0.0,
                guard_note="reject BUY: insufficient cash",
            )
    elif action == "SELL":
        if position_qty <= 0:
            return EnforcedDecision(
                action="HOLD",
                percentage=0.0,
                guard_note="reject SELL: no position (no shorts in v1)",
            )
        # percentage of position to sell
        sell_qty = position_qty * (pct / 100.0)
        if sell_qty <= 0:
            return EnforcedDecision(action="HOLD", percentage=0.0, guard_note="reject SELL: zero size")

    note = "; ".join(notes) if notes else None
    return EnforcedDecision(action=action, percentage=pct, guard_note=note)


def effective_price(price: float, side: str, settings: Settings) -> tuple[float, float]:
    """Return (execution_price, fees_paid_per_unit_basis) with fee + slippage."""
    if side not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")
    fee_rate = settings.fee_pct / 100.0
    slip_rate = settings.slippage_pct / 100.0
    if side == "BUY":
        exec_price = price * (1 + fee_rate + slip_rate)
    else:
        exec_price = price * (1 - fee_rate - slip_rate)
    fees = abs(price - exec_price)
    return exec_price, fees
