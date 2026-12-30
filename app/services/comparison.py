"""Head-to-head baseline vs agent on identical snapshots.

DEPRECATED (legacy intraday path). Superseded by app/services/evaluation.py, which
is daily, leakage-checked, single-engine, and reproducible. Known issues retained
here only for the legacy /runs API: it re-implements the fill math of
ledger.apply_trade (kept equal by tests/test_comparison_matches_ledger.py) and
calls the LLM live during "replay" (non-reproducible).
DO NOT wire the Phase-C agent into this module — use evaluation.py's pluggable
policies instead. See docs/13-reframed-plan.md and docs/15-phase-a-results.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.config import Settings
from app.models.entities import Run, Snapshot
from app.schemas.trade import TradeIntent
from app.services import agent as agent_service
from app.services.baseline import baseline_decision
from app.services.guards import enforce_decision
from app.services.regime import RegimeFeature, fetch_daily_history, regime_feature


SECONDS_PER_YEAR = 365 * 24 * 60 * 60


class BenchmarkUnavailableError(RuntimeError):
    """The benchmark history could not be fetched, so nothing can be replayed."""


@dataclass
class StrategyMetrics:
    name: str
    total_return: float
    annual_sharpe: float
    max_drawdown: float
    win_rate: float
    num_trades: int
    total_costs: float
    guard_interventions: int
    num_closes: int = 0
    regimes_seen: int = 0


@dataclass
class ComparisonReport:
    baseline: StrategyMetrics
    agent: StrategyMetrics
    headline_agent_minus_baseline: float
    snapshot_count: int
    sharpe_periods_per_year: float = 0.0
    warnings: list[str] = field(default_factory=list)


@dataclass
class _AgentCallBudget:
    """Ceiling on the opt-in replay's live agent calls (Settings.agent_max_calls).

    Internal bookkeeping only. Deliberately not a field of StrategyMetrics:
    the HTTP response is built from dataclasses.asdict() of that class.
    """

    limit: int
    calls: int = 0   # provider requests charged (first requests AND repairs)
    holds: int = 0   # decisions held because the ceiling was reached

    def allow_call(self) -> bool:
        """Charge one provider request if the ceiling allows it, else count a hold."""
        if self.calls >= self.limit:
            self.holds += 1
            return False
        self.calls += 1
        return True


def _annualization_factor(settings: Settings) -> tuple[float, float]:
    """(periods_per_year, sqrt(periods_per_year)) derived from poll cadence.

    Snapshot returns are sampled every ``poll_interval_seconds``; annualizing
    with sqrt(252) (a *daily*-bar factor) is wrong, so derive it from the real
    cadence instead.
    """
    interval = max(1, settings.poll_interval_seconds)
    periods = SECONDS_PER_YEAR / interval
    return periods, float(np.sqrt(periods))


def _build_regime_lookup(
    snapshots: list[Snapshot],
    benchmark_history: pd.DataFrame,
    settings: Settings,
) -> dict[date, RegimeFeature]:
    """Precompute one point-in-time regime feature per unique snapshot date.

    O(unique_days) instead of O(snapshots), and makes the replay point-in-time:
    each snapshot sees the regime as of its own timestamp, not the latest.
    """
    lookup: dict[date, RegimeFeature] = {}
    for snap_row in snapshots:
        key = snap_row.created_at.date()
        if key in lookup:
            continue
        lookup[key] = regime_feature(
            benchmark_history,
            window=settings.regime_window,
            k=settings.regime_k,            # was omitted: REGIME_K was inert here
            mode=settings.regime_mode,      # was never read anywhere
            bull_thresh=settings.regime_bull_thresh,
            bear_thresh=settings.regime_bear_thresh,
            as_of=snap_row.created_at,
        )
    return lookup


def _simulate_strategy(
    name: str,
    snapshots: list[Snapshot],
    settings: Settings,
    use_agent: bool,
    regime_lookup: dict,
    starting_cash: float | None = None,
    agent_budget: _AgentCallBudget | None = None,
) -> StrategyMetrics:
    # the run's OWN capital base — never the current .env value, which may have
    # changed since the run was created
    starting_cash = settings.starting_cash if starting_cash is None else starting_cash
    cash = starting_cash
    qty = 0.0
    avg_entry = 0.0
    equities: list[float] = []
    returns: list[float] = []
    wins = 0
    trades = 0
    closes = 0
    costs = 0.0
    interventions = 0
    prev_equity = cash
    states_seen: set[str] = set()
    _, ann_factor = _annualization_factor(settings)
    fee_rate = (settings.fee_pct + settings.slippage_pct) / 100.0
    if agent_budget is None:
        agent_budget = _AgentCallBudget(limit=int(getattr(settings, "agent_max_calls", 64)))

    for snap_row in snapshots:
        metrics = _snapshot_metrics(snap_row)
        feat = regime_lookup[snap_row.created_at.date()]
        states_seen.add(feat.state)
        if use_agent and not getattr(settings, "allow_legacy_agent_api", False):
            # FAIL CLOSED: this replay is reachable from an unauthenticated GET;
            # a live per-snapshot Anthropic call here has no cache, and its
            # ceiling is per replay. Without the explicit opt-in the agent leg
            # holds instead.
            intent = TradeIntent(action="HOLD", percentage=0.0,
                                 symbol=snap_row.symbol,
                                 reasoning="legacy agent API disabled (fail-closed)")
        elif use_agent and agent_budget.calls >= agent_budget.limit:
            # FAIL CLOSED: even opted in, the replay's provider requests are
            # bounded by the project's per-run ceiling. Past it the agent leg holds.
            agent_budget.holds += 1
            intent = TradeIntent(action="HOLD", percentage=0.0,
                                 symbol=snap_row.symbol,
                                 reasoning="agent call budget exhausted (fail-closed)")
        elif use_agent:
            # the helper charges agent_budget once per provider request, so a
            # JSON-repair request spends budget too and is refused past the ceiling
            decision = agent_service.get_agent_decision_sync(
                metrics, feat, snap_row.symbol, settings, agent_budget.allow_call
            )
            intent = TradeIntent(
                action=decision.action,
                percentage=decision.percentage,
                symbol=snap_row.symbol,
                reasoning=decision.reasoning,
            )
        else:
            intent = baseline_decision(feat, snap_row.symbol)

        enforced = enforce_decision(intent, cash, qty, snap_row.price, None, settings)
        if enforced.guard_note or (intent.action != enforced.action):
            interventions += 1

        price = snap_row.price
        if enforced.action == "BUY" and enforced.percentage > 0 and cash > 0:
            notional = cash * (enforced.percentage / 100.0)
            exec_p = price * (1 + fee_rate)
            buy_qty = notional / exec_p
            fee = notional - buy_qty * price
            if qty + buy_qty > 0:
                avg_entry = (avg_entry * qty + exec_p * buy_qty) / (qty + buy_qty)
            cash -= buy_qty * exec_p
            qty += buy_qty
            costs += abs(fee)
            trades += 1
        elif enforced.action == "SELL" and enforced.percentage > 0 and qty > 0:
            sell_qty = qty * (enforced.percentage / 100.0)
            exec_p = price * (1 - fee_rate)
            proceeds = sell_qty * exec_p
            fee = sell_qty * price - proceeds
            cash += proceeds
            qty -= sell_qty
            costs += abs(fee)
            trades += 1
            closes += 1
            if proceeds > sell_qty * avg_entry:
                wins += 1
            # flatten residual dust exactly like ledger.apply_trade does —
            # without this, "SELL 50%" every bear snapshot decays the position
            # exponentially forever and win_rate measures float residue
            if qty <= 1e-12:
                qty = 0.0
                avg_entry = 0.0

        equity = cash + qty * price
        if prev_equity > 0:
            r = equity / prev_equity - 1
            returns.append(r)
        equities.append(equity)
        prev_equity = equity

    ret_series = pd.Series(returns)
    eq = pd.Series(equities)
    total_return = (eq.iloc[-1] / starting_cash - 1) if len(eq) else 0.0
    sharpe = (
        float(ret_series.mean() / ret_series.std() * ann_factor)
        if len(ret_series) > 1 and ret_series.std() > 0
        else 0.0
    )
    if len(eq):
        roll_max = eq.cummax().clip(lower=starting_cash)   # capital at inception is a peak too
        dd_series = ((eq - roll_max) / roll_max).replace([np.inf, -np.inf], np.nan).dropna()
        dd = float(dd_series.min()) if len(dd_series) else 0.0
    else:
        dd = 0.0
    win_rate = wins / closes if closes else 0.0

    return StrategyMetrics(
        name=name,
        total_return=float(total_return),
        annual_sharpe=sharpe,
        max_drawdown=float(dd),
        win_rate=float(win_rate),
        num_trades=trades,
        total_costs=float(costs),
        guard_interventions=interventions,
        num_closes=closes,
        regimes_seen=len(states_seen),
    )


def _snapshot_metrics(snapshot: Snapshot) -> dict:
    if snapshot.payload_json:
        try:
            metrics = json.loads(snapshot.payload_json)
            if isinstance(metrics, dict):
                return metrics
        except json.JSONDecodeError:
            pass
    return {
        "symbol": snapshot.symbol,
        "price": snapshot.price,
        "volume": snapshot.volume,
        "timestamp": snapshot.created_at.isoformat(),
    }


def _trade_snapshots_for_run(run: Run, snapshots: list[Snapshot]) -> list[Snapshot]:
    """Only snapshots of the run's own trade symbol. The old `or snapshots`
    fallback silently MIXED every polled symbol into one equity curve when the
    trade symbol had no snapshots, fabricating +/-95% per-row 'returns'."""
    return [snapshot for snapshot in snapshots if snapshot.symbol == run.trade_symbol]


def _empty_report(warning: str) -> ComparisonReport:
    """An all-zero report carrying one warning, for runs with nothing to replay."""
    def _zero(name: str) -> StrategyMetrics:
        return StrategyMetrics(
            name=name, total_return=0.0, annual_sharpe=0.0, max_drawdown=0.0,
            win_rate=0.0, num_trades=0, total_costs=0.0, guard_interventions=0,
        )

    return ComparisonReport(
        baseline=_zero("baseline"),
        agent=_zero("agent"),
        headline_agent_minus_baseline=0.0,
        snapshot_count=0,
        warnings=[warning],
    )


def run_comparison(db: Session, run_id: int, settings: Settings) -> ComparisonReport:
    run = db.get(Run, run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    snapshots = (
        db.query(Snapshot).filter(Snapshot.run_id == run_id).order_by(Snapshot.created_at, Snapshot.id).all()
    )
    if not snapshots:
        return _empty_report("No snapshots for run; nothing to compare.")

    trade_snapshots = _trade_snapshots_for_run(run, snapshots)
    if not trade_snapshots:
        return _empty_report(f"No snapshots for trade symbol {run.trade_symbol!r}; "
                             "refusing to compare across mixed symbols.")
    try:
        history = fetch_daily_history(settings.benchmark_symbol, years=3)
    except Exception as exc:
        # an empty download (ValueError) or a network error: an operational
        # failure, not a client error and not an unknown run id
        raise BenchmarkUnavailableError(
            f"benchmark history for {settings.benchmark_symbol} is unavailable: {exc}"
        ) from exc
    regime_lookup = _build_regime_lookup(trade_snapshots, history, settings)
    base_cash = getattr(run, "starting_cash", None) or settings.starting_cash
    baseline = _simulate_strategy("baseline", trade_snapshots, settings, False,
                                  regime_lookup, starting_cash=base_cash)
    budget = _AgentCallBudget(limit=int(getattr(settings, "agent_max_calls", 64)))
    agent_m = _simulate_strategy("agent", trade_snapshots, settings, True,
                                 regime_lookup, starting_cash=base_cash, agent_budget=budget)
    periods_per_year, _ = _annualization_factor(settings)
    report = ComparisonReport(
        baseline=baseline,
        agent=agent_m,
        headline_agent_minus_baseline=agent_m.total_return - baseline.total_return,
        snapshot_count=len(trade_snapshots),
        sharpe_periods_per_year=periods_per_year,
    )
    report.warnings = _validate_report(report)
    # HONESTY: the Sharpe is annualised at the CURRENT poll cadence setting,
    # which need not be the cadence this run was recorded at
    gaps = sorted(
        (later.created_at - earlier.created_at).total_seconds()
        for earlier, later in zip(trade_snapshots, trade_snapshots[1:])
    )
    if len(gaps) >= 2:
        mid = len(gaps) // 2
        # an even number of gaps has two middle values: the median is their mean
        median = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
        interval = max(1, settings.poll_interval_seconds)
        if median > 0 and not 0.5 <= median / interval <= 2:
            # name the setting itself; a value under 1 is used as 1, so say that too
            configured = settings.poll_interval_seconds
            stated = f"{configured}" if configured >= 1 else f"{configured} (treated as {interval})"
            report.warnings.append(
                f"Snapshots are a median {median:.0f} s apart but POLL_INTERVAL_SECONDS is "
                f"{stated}: the Sharpe is annualised at the configured cadence "
                f"({periods_per_year:,.0f}/yr), not the recorded one."
            )
    if budget.holds:
        report.warnings.append(
            f"Agent call budget ({budget.limit}) exhausted after {budget.calls} live requests; "
            f"{budget.holds} agent decisions were HOLD."
        )
    # HONESTY: say so when the agent leg never ran. Without the opt-in the
    # replay fail-closes every agent decision to HOLD, and without a key the
    # legacy agent returns HOLD too; the table would otherwise read as a result.
    agent_leg_off = None
    if not getattr(settings, "allow_legacy_agent_api", False):
        agent_leg_off = "the legacy agent API is disabled (fail-closed)"
    elif not settings.anthropic_api_key:
        agent_leg_off = "no ANTHROPIC_API_KEY is set"
    elif settings.agent_cache_only:
        agent_leg_off = "AGENT_CACHE_ONLY is set and the legacy agent has no response cache"
    if agent_leg_off:
        report.warnings.append(
            f"Agent leg did not run: {agent_leg_off}, so the agent column is a constant HOLD "
            "and the headline is minus the baseline return, not a comparison."
        )
    return report


def _validate_report(report: ComparisonReport) -> list[str]:
    """Fail loud on internally inconsistent / non-meaningful comparisons."""
    warnings: list[str] = []
    seen = max(report.baseline.regimes_seen, report.agent.regimes_seen)
    if seen <= 1:
        warnings.append(
            f"Constant-regime run: only {seen} distinct regime across the replay — "
            "baseline is effectively a fixed decision; the comparison is not meaningful. "
            "Replay snapshots spanning multiple benchmark days."
        )
    for m in (report.baseline, report.agent):
        for fieldname in ("total_return", "annual_sharpe", "max_drawdown", "win_rate"):
            val = getattr(m, fieldname)
            if not math.isfinite(val):
                warnings.append(f"{m.name}.{fieldname} is non-finite ({val}).")
    if report.snapshot_count > 1 and report.sharpe_periods_per_year <= 0:
        warnings.append("Sharpe annualization factor unresolved (check poll_interval_seconds).")
    return warnings


def format_report(report: ComparisonReport) -> str:
    if report.snapshot_count == 0:
        # nothing was replayed: an all-zero table would read as a flat result
        lines = [
            "=== Comparison Report (identical snapshots) ===",
            "Nothing was replayed; no metrics to report.",
        ]
        if report.warnings:
            lines.append("")
            lines.append("⚠ VALIDATION WARNINGS:")
            lines.extend(f"  - {w}" for w in report.warnings)
        return "\n".join(lines)
    b, a = report.baseline, report.agent
    sharpe_label = (
        f"Sharpe (ann@{report.sharpe_periods_per_year:,.0f}/yr)"
        if report.sharpe_periods_per_year
        else "Sharpe"
    )
    lines = [
        "=== Comparison Report (identical snapshots) ===",
        f"Snapshots: {report.snapshot_count}  |  Distinct regimes: "
        f"baseline={b.regimes_seen} agent={a.regimes_seen}",
        "",
        f"{'Metric':<26} {'Baseline':>12} {'Agent':>12}",
        f"{'Total return':<26} {b.total_return:>12.2%} {a.total_return:>12.2%}",
        f"{sharpe_label:<26} {b.annual_sharpe:>12.3f} {a.annual_sharpe:>12.3f}",
        f"{'Max drawdown':<26} {b.max_drawdown:>12.2%} {a.max_drawdown:>12.2%}",
        # no close means no win rate: 0.00% would read as "every close lost"
        f"{'Win rate (per close)':<26} "
        f"{(f'{b.win_rate:.2%}' if b.num_closes else 'n/a'):>12} "
        f"{(f'{a.win_rate:.2%}' if a.num_closes else 'n/a'):>12}",
        f"{'Trades':<26} {b.num_trades:>12} {a.num_trades:>12}",
        f"{'Closes':<26} {b.num_closes:>12} {a.num_closes:>12}",
        f"{'Total costs':<26} {b.total_costs:>12.2f} {a.total_costs:>12.2f}",
        f"{'Guard interventions':<26} {b.guard_interventions:>12} {a.guard_interventions:>12}",
        "",
        f"Headline (agent - baseline return): {report.headline_agent_minus_baseline:+.2%}",
    ]
    if report.warnings:
        lines.append("")
        lines.append("⚠ VALIDATION WARNINGS:")
        lines.extend(f"  - {w}" for w in report.warnings)
    return "\n".join(lines)


