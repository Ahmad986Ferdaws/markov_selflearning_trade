"""Phase A/C CLI — daily walk-forward evaluation (accuracy + trading).

Usage:
  evaluate-cli                       # baseline + buy-and-hold (uses pinned snapshot)
  evaluate-cli --refresh             # re-pull fresh data and re-pin
  evaluate-cli --provider ollama     # add the LLM agent as a third policy (local)
  evaluate-cli --provider anthropic  # add the LLM agent (hosted; needs ANTHROPIC_API_KEY)
  evaluate-cli --provider X --cache-only  # replay the agent from its on-disk cache; NO live calls
  evaluate-cli --symbol SPY --years 20    # another pinned snapshot (data/snapshots/SPY_20y.pkl)
  evaluate-cli --help

Only --refresh fetches market data: any (symbol, years) that is not already
pinned under data/snapshots/ is refused otherwise. A live --provider run (not
--cache-only) also calls the model, starting with a health-check completion.

The provider can also be set once via LLM_PROVIDER in .env. The agent's responses
are cached to data/agent_cache/, so a re-run is free and reproducible.
"""

import argparse
import sys
from typing import NoReturn

from pydantic import ValidationError

from app.config import get_settings, settings_error_text
from app.services.data_cache import load_or_fetch, save_run_record, snapshot_path
from app.services.evaluation import (
    DEFAULT_POLICIES,
    _validate_controls,
    evaluate,
    format_daily_report,
)


def _parse_floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(",") if x.strip())


def _parse_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluate-cli",
        allow_abbrev=False,   # `--ref` must not silently mean --refresh (a live fetch)
        description="Daily walk-forward evaluation on the pinned snapshot: regime "
                    "prediction accuracy vs persistence, and trading vs buy-and-hold "
                    "net of costs. Optionally adds the LLM agent as a third policy.",
    )
    p.add_argument("--provider", choices=("anthropic", "ollama", "none"), type=str.lower,
                   help="add the LLM agent as a third policy (overrides LLM_PROVIDER)")
    p.add_argument("--cache-only", action="store_true",
                   help="replay the agent from its on-disk response cache; never make a live call")
    p.add_argument("--refresh", action="store_true",
                   help="pull data from yfinance and (re-)pin the snapshot; the only way "
                        "this command fetches data (a live --provider run also calls the model)")
    p.add_argument("--symbol", help="ticker to evaluate (default: REGIME_SYMBOL from .env); "
                                    "must already be pinned under data/snapshots unless --refresh")
    p.add_argument("--years", type=int, default=3,
                   help="history span in years; selects data/snapshots/<symbol>_<years>y.pkl (default 3)")
    return p


def _fail(message: str) -> NoReturn:
    print(f"evaluate-cli: {message}", file=sys.stderr)
    raise SystemExit(2)


def _build_policies(settings, cache_only: bool = False):
    """Return (policies, agent_fn_or_None). Adds the LLM agent iff a provider is
    configured AND reachable — so results never contain a silently-flat agent.
    In cache-only (replay) mode no live call is ever made, so no health check."""
    from app.services.agent_policy import CACHE_DIR, ResponseCache, build_agent_policy, make_provider

    policies = dict(DEFAULT_POLICIES)
    provider = make_provider(settings)
    if provider is None:
        return policies, None

    cache_only = cache_only or bool(getattr(settings, "agent_cache_only", False))
    if cache_only:
        print(f"[agent] provider={provider.id} model={provider.model} — CACHE-ONLY replay "
              f"(no live calls will be made)", flush=True)
    else:
        print(f"[agent] provider={provider.id} model={provider.model} — health check...", flush=True)
        if not provider.health():
            print(f"[agent] provider '{provider.id}' unreachable; running WITHOUT the agent "
                  f"(baseline + buy-and-hold only).")
            return policies, None

    safe_model = provider.model.replace(":", "-").replace("/", "-") or "model"
    cache = ResponseCache(CACHE_DIR / f"{provider.id}_{safe_model}.json")
    agent = build_agent_policy(
        provider, cache,
        max_unique_calls=int(getattr(settings, "agent_max_calls", 64)),
        cache_only=cache_only,
    )
    policies["agent"] = agent
    print(f"[agent] enabled (cache: {len(cache._d)} prior responses)")
    return policies, agent


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.years < 1:
        _fail("--years must be a positive integer")
    try:
        s = get_settings()
    except ValidationError as error:
        _fail(f"invalid setting in the environment: {settings_error_text(error)}")
    if args.provider:
        s = s.model_copy(update={"llm_provider": args.provider})
    # The flag asks for an agent replay; with no provider there is no agent, and
    # the run used to fall through to a plain baseline record and exit 0. Only
    # the flag is a request: AGENT_CACHE_ONLY alone stays a standing safety switch.
    if args.cache_only and (s.llm_provider or "").strip().lower() in ("none", ""):
        _fail("--cache-only replays the agent and needs a provider (--provider or LLM_PROVIDER)")
    # Same hole one step on: anthropic with no key builds no provider either
    # (make_provider returns None), and the replay became a baseline record.
    if (args.cache_only and (s.llm_provider or "").strip().lower() == "anthropic"
            and not (s.anthropic_api_key or "")):
        _fail("--cache-only with the anthropic provider needs ANTHROPIC_API_KEY set "
              "(it is not used: a replay makes no call)")
    # The live flag had the same hole: no key, no provider, and the run was saved
    # as a plain baseline record. Only the flag is a request; LLM_PROVIDER from
    # .env with no key keeps running the baseline (make_provider warns).
    if args.provider == "anthropic" and not args.cache_only and not (s.anthropic_api_key or ""):
        _fail("--provider anthropic needs ANTHROPIC_API_KEY set; "
              "without it the run would be saved without the agent")
    if args.symbol is not None and not args.symbol.strip():
        _fail("--symbol must not be empty")
    # Yahoo tickers are upper-case; a lower-case spelling would only "work" on a
    # case-insensitive filesystem and then write a second record family.
    symbol = (args.symbol if args.symbol is not None else s.regime_symbol).strip().upper()
    if not symbol:      # a blank flag stopped above, so this one came from .env
        _fail("REGIME_SYMBOL must not be empty")
    # Never reach the network by accident: without --refresh the (symbol, years)
    # pair must already be pinned, whatever flags got it here.
    if not args.refresh and not snapshot_path(symbol, args.years).exists():
        _fail(f"no pinned snapshot for {symbol} ({args.years}y) at "
              f"{snapshot_path(symbol, args.years)}; pass --refresh to fetch and pin it")

    # A typo in a .env knob used to surface as a raw traceback after the data
    # load; validate the grid before touching data or a provider.
    try:
        grid_windows = _parse_ints(s.eval_grid_windows)
        grid_k = _parse_floats(s.eval_grid_k)
    except ValueError as error:
        _fail(f"invalid EVAL_GRID_WINDOWS / EVAL_GRID_K in the environment ({error})")
    # range checks too, so a bad knob never reaches a fetch, a re-pin or a health ping
    try:
        _validate_controls(s.eval_train_frac, grid_windows, grid_k, s.fee_pct, s.slippage_pct, 60)
    except ValueError as error:
        _fail("invalid evaluation settings in the environment "
              f"(EVAL_TRAIN_FRAC / EVAL_GRID_WINDOWS / EVAL_GRID_K): {error}")

    # The load can fail in ways the checks above cannot see (an unknown ticker or
    # a dropped connection under --refresh, a truncated pickle); one line, not a
    # traceback. Exception, not BaseException: Ctrl-C still interrupts.
    try:
        history, source = load_or_fetch(symbol, years=args.years, refresh=args.refresh)
    except Exception as error:
        _fail(f"could not load {symbol} ({args.years}y): {error}")
    print(f"[data] {source}")

    policies, agent = _build_policies(s, cache_only=args.cache_only)

    try:
        report = evaluate(
            history,
            symbol=symbol,
            train_frac=s.eval_train_frac,
            grid_windows=grid_windows,
            grid_k=grid_k,
            fee_pct=s.fee_pct,
            slippage_pct=s.slippage_pct,
            policies=policies,
        )
    except ValueError as error:
        _fail(str(error))
    finally:
        # On every way out, Ctrl-C and a refused run included: the replies in
        # memory were already paid for, and a re-run is only free if they are kept.
        if agent is not None:
            # A failed save must not cost the finished run its report and record,
            # nor replace the Ctrl-C or the refusal already on its way out.
            try:
                agent.cache.save()
            except OSError as error:
                print(f"[agent] WARNING: could not save the response cache ({error}); "
                      "a re-run will pay for these replies again", file=sys.stderr)
    # The provenance counters below are only printed; the saved record would
    # show an agent row with no caveat. Held decisions go into the report's own
    # warnings, so the record and anything that reads it carry them too.
    if agent is not None and agent.stats.decisions:
        st = agent.stats
        held = st.unparseable_hold + st.errors + st.budget_holds + st.cache_only_holds
        if held:
            report.warnings.append(
                f"Agent row: {held} of {st.decisions} decisions held the prior position "
                f"instead of using a model reply (unparseable {st.unparseable_hold}, "
                f"error {st.errors}, budget {st.budget_holds}, "
                f"cache-only {st.cache_only_holds}); treat the agent row accordingly.")
    print(format_daily_report(report))

    if agent is not None:
        print(f"\n[agent] unique model calls: {agent.cache.misses}  "
              f"cache hits: {agent.cache.hits}  errors: {agent.stats.errors}")
        # Decision provenance: how each agent position was actually obtained.
        # A measured histogram (not a self-asserted accuracy) — the project's
        # honesty idiom applied to the agent. Lots of salvage/hold == read the
        # agent row with suspicion.
        st = agent.stats
        if st.decisions:
            clean = st.strict_json / st.decisions
            print(f"[agent] decision quality ({st.decisions} decisions): "
                  f"strict-JSON {st.strict_json}  "
                  f"salvaged-labeled {st.salvaged_labeled}  "
                  f"salvaged-number {st.salvaged_single_number}  "
                  f"held(unparseable) {st.unparseable_hold}  "
                  f"held(error) {st.errors}  "
                  f"held(budget) {st.budget_holds}  "
                  f"held(cache-only) {st.cache_only_holds}   [{clean:.0%} clean]")
        if st.budget_holds:
            print("[agent] WARNING: the unique-call budget was exhausted mid-run; "
                  "later decisions held the prior position. Raise AGENT_MAX_CALLS "
                  "only if the call count (and cost) is intended.")
        if st.errors:
            print("[agent] WARNING: some calls failed mid-run and held the prior position; "
                  "treat the agent row with caution.")

    # The last step outside a handler: a read-only results/ or an existing record
    # whose bytes differ ended a finished run in a traceback. One line, exit 2.
    try:
        path = save_run_record(report)
    except (OSError, ValueError) as error:
        _fail(f"could not save the run record: {error}")
    print(f"\n[record] saved -> {path}")


if __name__ == "__main__":
    main()
