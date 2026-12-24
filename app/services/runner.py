"""Background polling loop for active runs.

DEPRECATED (legacy 15-second intraday loop). Superseded by the daily evaluation
path (app/services/evaluation.py + evaluate-cli). Retained only for the legacy
/runs API. Known limit: the in-memory run registry orphans runs on restart. Not
the integration point for the Phase-C LLM agent. See docs/13-reframed-plan.md.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime, timezone

from sqlalchemy.orm import Session

from app.config import Settings
from app.db import get_session_factory
from app.models.entities import Run
from app.schemas.snapshot import NormalizedSnapshot
from app.schemas.trade import TradeIntent
from app.services import agent as agent_service
from app.services.baseline import baseline_decision
from app.services.ingestion import get_provider
from app.services.ledger import apply_trade, persist_snapshot
from app.services.regime import fetch_daily_history, regime_feature

logger = logging.getLogger(__name__)

_active_tasks: dict[int, asyncio.Task[None]] = {}
_stop_flags: dict[int, bool] = {}


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


def _select_trade_snapshot(
    snapshots: list[NormalizedSnapshot],
    trade_symbol: str,
) -> tuple[NormalizedSnapshot | None, str, float | None]:
    for snapshot in snapshots:
        if snapshot.symbol == trade_symbol:
            return snapshot, trade_symbol, snapshot.price
    # No cross-symbol fallback: trading whatever symbol happened to be polled
    # first silently mixed instruments into one position (review finding 3).
    # Skip the poll instead; the loop retries next interval.
    return None, trade_symbol, None


def request_stop(run_id: int) -> None:
    _stop_flags[run_id] = True
    task = _active_tasks.get(run_id)
    if task and not task.done():
        # stop_run is a sync route, so FastAPI calls this from a worker thread,
        # and asyncio.Task.cancel is not thread-safe: hand the cancel to the
        # task's own loop, which also wakes it if it is idle in its selector
        task.get_loop().call_soon_threadsafe(task.cancel)


async def run_loop(run_id: int, settings: Settings) -> None:
    factory = get_session_factory()
    benchmark_history = None
    # per-run ceiling on live agent requests (JSON repairs included), the same
    # AGENT_MAX_CALLS the comparison replay uses; past it the agent HOLDs
    agent_calls = 0
    agent_budget_warned = False

    def allow_agent_call() -> bool:
        nonlocal agent_calls, agent_budget_warned
        if agent_calls >= settings.agent_max_calls:
            if not agent_budget_warned:
                logger.warning("run %s: agent call budget (%s) exhausted; holding",
                               run_id, settings.agent_max_calls)
                agent_budget_warned = True
            return False
        agent_calls += 1
        return True

    benchmark_day = _utc_today()
    try:
        benchmark_history = await asyncio.to_thread(fetch_daily_history, settings.benchmark_symbol, years=3)
    except asyncio.CancelledError:
        # request_stop cancelled us mid-download: skip the loop, still finalise
        _stop_flags[run_id] = True
    except Exception:
        # A dead benchmark fetch used to kill the coroutine here, leaving the
        # row "running" and both registries holding a finished task forever.
        logger.exception("run_loop benchmark fetch failed run_id=%s; stopping run", run_id)
        _stop_flags[run_id] = True

    while not _stop_flags.get(run_id, False):
        db: Session = factory()
        try:
            run = db.get(Run, run_id)
            if run is None or run.status != "running":
                break
            provider_name = run.ingestion_provider
            try:
                provider = get_provider(provider_name)
            except ValueError:                  # unknown provider name
                provider = None
            watchlist = [s.strip() for s in run.watchlist.split(",") if s.strip()]
            # hand the pooled connection back before awaiting the network: enough
            # runs parked in poll used to drain the pool and freeze the event loop
            db.commit()
            try:
                snaps = None if provider is None else await provider.poll(watchlist)
            except NotImplementedError:         # a stub provider (dexscreener)
                snaps = None
            if snaps is None:
                # retrying can never succeed: stop instead of erroring every poll
                logger.error("run_loop run_id=%s: ingestion provider %r is unavailable; stopping run",
                             run_id, provider_name)
                break
            for snap in snaps:
                persist_snapshot(db, run_id, snap)
            trade_snapshot, trade_symbol, trade_price = _select_trade_snapshot(snaps, run.trade_symbol)
            if trade_price is None:
                db.close()                      # not held through the sleep either
                await asyncio.sleep(settings.poll_interval_seconds)
                continue

            today = _utc_today()
            if today > benchmark_day:
                # persist_snapshot and run.trade_symbol checked a connection out
                # again: hand it back before this network await too
                db.commit()
                # regime_feature uses only bars before the poll's day, so the frame
                # fetched at start never gains a bar: a long run kept its first label
                try:
                    benchmark_history = await asyncio.to_thread(
                        fetch_daily_history, settings.benchmark_symbol, years=3)
                    benchmark_day = today
                except Exception:
                    logger.warning("run %s: benchmark refresh failed; keeping the %s history and "
                                   "retrying next poll", run_id, benchmark_day, exc_info=True)

            # k and mode are the knobs that actually move a zscore label;
            # bull/bear_thresh only matter in absolute mode. Review found the
            # legacy paths passed only the inert pair, so REGIME_K in .env
            # changed nothing here while regime-cli honoured it.
            feat = regime_feature(
                benchmark_history,
                window=settings.regime_window,
                k=settings.regime_k,
                mode=settings.regime_mode,
                bull_thresh=settings.regime_bull_thresh,
                bear_thresh=settings.regime_bear_thresh,
                as_of=trade_snapshot.timestamp if trade_snapshot else None,
            )

            if run.strategy == "agent" and not settings.allow_legacy_agent_api:
                # belt-and-suspenders with the route guard: a pre-existing DB
                # row must not spend the key either — fail closed to baseline
                logger.warning("run %s: strategy=agent refused (legacy agent API "
                               "disabled); using baseline decision", run_id)
                intent = baseline_decision(feat, trade_symbol)
            elif run.strategy == "agent":
                # the model call is a network await too: hand the connection back
                # first, as before the poll (run.strategy just checked one out)
                db.commit()
                decision = await agent_service.get_agent_decision(
                    trade_snapshot.truncated_metrics() if trade_snapshot else {},
                    feat,
                    trade_symbol,
                    settings,
                    request_budget=allow_agent_call,
                )
                intent = TradeIntent(
                    action=decision.action,
                    percentage=decision.percentage,
                    symbol=trade_symbol,
                    reasoning=decision.reasoning,
                )
            else:
                intent = baseline_decision(feat, trade_symbol)

            apply_trade(db, run, intent, trade_price, settings)
            db.refresh(run)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("run_loop error run_id=%s", run_id)
        finally:
            db.close()
        try:
            await asyncio.sleep(settings.poll_interval_seconds)
        except asyncio.CancelledError:
            # request_stop cancelled the sleep between polls, where a healthy
            # loop spends almost all its time: break so the run is finalised
            break

    try:
        db = factory()
        try:
            run = db.get(Run, run_id)
            if run:
                run.status = "stopped"
                db.commit()
        finally:
            db.close()
    except Exception:
        # a locked database used to end the task here with both registries
        # still holding it; the row may still say "running" after this
        logger.exception("run_loop could not mark run_id=%s stopped", run_id)
    finally:
        _active_tasks.pop(run_id, None)
        _stop_flags.pop(run_id, None)


def start_run_task(run_id: int, settings: Settings) -> asyncio.Task[None]:
    _stop_flags[run_id] = False
    task = asyncio.create_task(run_loop(run_id, settings))
    _active_tasks[run_id] = task
    return task


async def stop_all_runs() -> None:
    """Stop every run still looping and wait until each one is finalised.

    Called when the web app shuts down. On SIGTERM uvicorn runs the lifespan
    shutdown and then re-raises the signal before asyncio cancels the tasks,
    so without this the rows stayed "running" after an orderly stop.
    """
    tasks = {run_id: task for run_id, task in _active_tasks.items() if not task.done()}
    for run_id in tasks:
        request_stop(run_id)
    await asyncio.gather(*tasks.values(), return_exceptions=True)
