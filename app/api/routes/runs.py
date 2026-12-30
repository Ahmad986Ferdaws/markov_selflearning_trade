import dataclasses
from datetime import timezone
from typing import Annotated

from fastapi import APIRouter, Depends, Path
from sqlalchemy.orm import Session

from app.config import Settings
from app.dependencies import get_db_dep, get_settings_dep
from app.exceptions import ApiError
from app.models.entities import Run, Snapshot, Trade
from app.schemas.runs import (
    ComparisonResponse,
    CreateRunRequest,
    ErrorResponse,
    RunStatusResponse,
    StrategyMetricsResponse,
    TradeRecordResponse,
)
from app.services.comparison import BenchmarkUnavailableError, format_report, run_comparison
from app.services.ledger import mark_to_market
from app.services.runner import request_stop, start_run_task

DbSession = Annotated[Session, Depends(get_db_dep)]
AppSettings = Annotated[Settings, Depends(get_settings_dep)]
# SQLite's INTEGER primary key is a signed 64-bit value: an id outside that
# range is a 422 here instead of an OverflowError (a 500) from the driver.
RunId = Annotated[int, Path(ge=-(2**63), le=2**63 - 1)]

router = APIRouter(prefix="/runs", tags=["runs"])

# OpenAPI documentation only: the bodies api_error_handler already returns.
_UNKNOWN_RUN = {404: {"model": ErrorResponse, "description": "Unknown run id"}}
_REFUSED = {400: {
    "model": ErrorResponse,
    "description": "Refused: the dexscreener provider is deferred, or strategy "
                   '"agent" without ALLOW_LEGACY_AGENT_API, or an opted-in agent run '
                   "that could only hold (no ANTHROPIC_API_KEY, or AGENT_CACHE_ONLY)",
}}
_BENCHMARK_UNAVAILABLE = {503: {
    "model": ErrorResponse,
    "description": "The benchmark history could not be fetched",
}}


@router.post("", response_model=RunStatusResponse, responses=_REFUSED)
async def create_run(
    body: CreateRunRequest,
    db: DbSession,
    settings: AppSettings,
) -> RunStatusResponse:
    if body.ingestion_provider == "dexscreener":
        raise ApiError("dexscreener provider deferred until after Phase 1 gate", 400)
    if body.strategy == "agent" and not settings.allow_legacy_agent_api:
        raise ApiError(
            "The LLM agent is CLI-only and cannot be triggered through the web "
            "API (it would spend the server's API key; AGENT_MAX_CALLS caps each "
            "run, not the number of runs). "
            "Run it via evaluate-cli, or deliberately set "
            "ALLOW_LEGACY_AGENT_API=true for local experimentation.",
            400,
        )
    if body.strategy == "agent" and (not settings.anthropic_api_key or settings.agent_cache_only
                                     or settings.agent_max_calls == 0):
        # the legacy agent HOLDs on every poll without a key, in cache-only
        # mode (it has no cache), or with a call ceiling of 0 (the budget is
        # spent before the first call): refuse instead of reporting a running agent
        reason = ("no ANTHROPIC_API_KEY is set" if not settings.anthropic_api_key
                  else "AGENT_CACHE_ONLY is set and the legacy agent has no response cache"
                  if settings.agent_cache_only
                  else "AGENT_MAX_CALLS is 0")
        raise ApiError(f"strategy 'agent' cannot run: {reason}, so every decision would be HOLD.", 400)
    trade_symbol = body.trade_symbol or body.watchlist[0]
    run = Run(
        strategy=body.strategy,
        ingestion_provider=body.ingestion_provider,
        status="running",
        watchlist=",".join(body.watchlist),
        trade_symbol=trade_symbol,
        cash=settings.starting_cash,
        starting_cash=settings.starting_cash,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    # start_run_task (not BackgroundTasks): registers the asyncio task so
    # request_stop's cancel works, resets any sticky stop flag from a previous
    # run with the same id, and frees this request instead of pinning it on an
    # infinite loop (review findings 5+6).
    start_run_task(run.id, settings)
    return _run_to_response(run, 0.0)


@router.get("/{run_id}", response_model=RunStatusResponse, responses=_UNKNOWN_RUN)
def get_run(
    run_id: RunId,
    db: DbSession,
) -> RunStatusResponse:
    run = db.get(Run, run_id)
    if not run:
        raise ApiError(f"Run {run_id} not found", 404)
    last_price = _last_price(db, run)
    unrealized = mark_to_market(run, last_price) if last_price is not None else 0.0
    return _run_to_response(run, unrealized)


@router.get("/{run_id}/trades", response_model=list[TradeRecordResponse], responses=_UNKNOWN_RUN)
def list_trades(run_id: RunId, db: DbSession) -> list[TradeRecordResponse]:
    run = db.get(Run, run_id)
    if not run:
        raise ApiError(f"Run {run_id} not found", 404)
    trades = db.query(Trade).filter(Trade.run_id == run_id).order_by(Trade.created_at, Trade.id).all()
    return [
        TradeRecordResponse(
            id=t.id,
            symbol=t.symbol,
            intent_action=t.intent_action,
            intent_percentage=t.intent_percentage,
            enforced_action=t.enforced_action,
            enforced_percentage=t.enforced_percentage,
            quantity=t.quantity,
            execution_price=t.execution_price,
            fees_paid=t.fees_paid,
            guard_note=t.guard_note,
            # SQLite's CURRENT_TIMESTAMP is UTC, but DateTime(timezone=True) reads back
            # naive on SQLite: mark it UTC so the string carries an offset on every backend.
            created_at=(t.created_at if t.created_at.tzinfo
                        else t.created_at.replace(tzinfo=timezone.utc)).isoformat(),
        )
        for t in trades
    ]


@router.post("/{run_id}/stop", response_model=RunStatusResponse, responses=_UNKNOWN_RUN)
def stop_run(
    run_id: RunId,
    db: DbSession,
) -> RunStatusResponse:
    run = db.get(Run, run_id)
    if not run:
        raise ApiError(f"Run {run_id} not found", 404)
    request_stop(run_id)
    run.status = "stopped"
    db.commit()
    db.refresh(run)
    last_price = _last_price(db, run)
    unrealized = mark_to_market(run, last_price) if last_price is not None else 0.0
    return _run_to_response(run, unrealized)


@router.get("/{run_id}/comparison", response_model=ComparisonResponse,
            responses={**_UNKNOWN_RUN, **_BENCHMARK_UNAVAILABLE})
def get_comparison(
    run_id: RunId,
    db: DbSession,
    settings: AppSettings,
) -> ComparisonResponse:
    if db.get(Run, run_id) is None:
        raise ApiError(f"Run {run_id} not found", 404)
    try:
        report = run_comparison(db, run_id, settings)
    except BenchmarkUnavailableError as exc:
        raise ApiError(str(exc), 503) from exc
    return ComparisonResponse(
        report_text=format_report(report),
        headline_agent_minus_baseline=report.headline_agent_minus_baseline,
        baseline=StrategyMetricsResponse(**dataclasses.asdict(report.baseline)),
        agent=StrategyMetricsResponse(**dataclasses.asdict(report.agent)),
        snapshot_count=report.snapshot_count,
        sharpe_periods_per_year=report.sharpe_periods_per_year,
        warnings=report.warnings,
    )


def _last_price(db: Session, run: Run) -> float | None:
    snap = (
        db.query(Snapshot)
        .filter(Snapshot.run_id == run.id, Snapshot.symbol == run.trade_symbol)
        .order_by(Snapshot.created_at.desc(), Snapshot.id.desc())
        .first()
    )
    # No fallback to another symbol's snapshot: marking a BTC position to an
    # ETH price is the same cross-symbol mixing the runner and the comparison
    # replay already refuse. None means "no snapshot of the trade symbol";
    # 0.0 is a real quote, and the position is marked to it.
    return snap.price if snap else None


def _run_to_response(run: Run, unrealized: float) -> RunStatusResponse:
    return RunStatusResponse(
        id=run.id,
        strategy=run.strategy,
        ingestion_provider=run.ingestion_provider,
        status=run.status,
        watchlist=[s.strip() for s in run.watchlist.split(",") if s.strip()],
        trade_symbol=run.trade_symbol,
        cash=run.cash,
        position_qty=run.position_qty,
        unrealized_pnl=unrealized,
        realized_pnl=run.realized_pnl,
    )
