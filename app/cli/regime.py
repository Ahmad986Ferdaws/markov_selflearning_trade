"""Phase 0 CLI — the standalone regime report on the pinned snapshot.

Usage:
  regime-cli                          # settings from .env (REGIME_SYMBOL, REGIME_WINDOW, REGIME_K, ...)
  regime-cli --symbol ETH-USD         # one-off override; .env is untouched
  regime-cli --window 30 --k 0.2      # the headline's chosen config
  regime-cli --symbol SPY --years 20  # the 20-year pinned snapshot

Every flag overrides the matching setting for this invocation only. The report
reads the committed snapshot in data/snapshots/ when one exists.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence

from pydantic import ValidationError

from app.config import get_settings, settings_error_text
from app.services.regime import run_phase0_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="regime-cli",
        description="Phase 0 Markov regime report. Simulation only; reads the pinned snapshot.",
        allow_abbrev=False,
    )
    parser.add_argument("--symbol", help="ticker to report on (default: REGIME_SYMBOL)")
    parser.add_argument("--window", type=int, help="trailing window in days (default: REGIME_WINDOW)")
    parser.add_argument("--k", type=float,
                        help="z-score multiple for bull/bear (default: REGIME_K); refused when "
                             "REGIME_MODE=absolute, where it has no effect")
    parser.add_argument("--fee-pct", type=float, help="one-way fee in percent (default: FEE_PCT)")
    parser.add_argument("--slippage-pct", type=float,
                        help="one-way slippage in percent (default: SLIPPAGE_PCT)")
    parser.add_argument("--years", type=int,
                        help="history length in years; selects the matching pinned snapshot "
                             "(default: 3)")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    # argparse's float() happily accepts "nan" and "inf"; neither survives a
    # comparison, so each would slip past a plain range check and reach the
    # labelling rule, where NaN makes every day sideways without a word.
    if args.window is not None and args.window < 2:
        parser.error("--window must be at least 2 (a rolling mean needs two bars)")
    if args.k is not None and not (math.isfinite(args.k) and args.k >= 0):
        parser.error("--k must be a finite, non-negative number (it multiplies a standard deviation)")
    for name in ("fee_pct", "slippage_pct"):
        value = getattr(args, name)
        if value is not None and not (math.isfinite(value) and 0 <= value < 100):
            parser.error(f"--{name.replace('_', '-')} must be a finite percentage in [0, 100)")
    if args.years is not None and args.years < 1:
        parser.error("--years must be at least 1 (it names the pinned snapshot's history length)")
    # "" or "   " would otherwise fall through `or` to REGIME_SYMBOL (reporting
    # on a symbol nobody asked for) or name a snapshot path "   _3y.pkl".
    if args.symbol is not None and not args.symbol.strip():
        parser.error("--symbol must not be blank")
    try:
        s = get_settings()
    except ValidationError as error:
        parser.error(f"invalid setting in the environment: {settings_error_text(error)}")
    # A flag that cannot act is refused, not ignored: absolute mode never reads k.
    # REGIME_K from .env stays inert there, as .env.example documents.
    if args.k is not None and s.regime_mode == "absolute":
        parser.error("--k has no effect when REGIME_MODE=absolute "
                     "(labels use REGIME_BULL_THRESH / REGIME_BEAR_THRESH)")
    # The same range checks for a value that comes from .env instead of a flag.
    # Settings bounds the costs when it loads, so a real FEE_PCT=-5 already
    # stopped above; these checks do not rely on that.
    # The message names the variable, since there is no flag to point at.
    if args.window is None and s.regime_window < 2:
        parser.error("REGIME_WINDOW must be at least 2 (a rolling mean needs two bars)")
    if args.k is None and not (math.isfinite(s.regime_k) and s.regime_k >= 0):
        parser.error("REGIME_K must be a finite, non-negative number (it multiplies a standard deviation)")
    for name in ("fee_pct", "slippage_pct"):
        value = getattr(s, name)
        if getattr(args, name) is None and not (math.isfinite(value) and 0 <= value < 100):
            parser.error(f"{name.upper()} must be a finite percentage in [0, 100)")
    # Each rate is in range, but together they can still take a whole fill (the
    # daily engine refuses that too); a flag and a setting are summed alike.
    fee_pct = s.fee_pct if args.fee_pct is None else args.fee_pct
    slippage_pct = s.slippage_pct if args.slippage_pct is None else args.slippage_pct
    if fee_pct + slippage_pct >= 100:
        parser.error("fee and slippage together must be below 100 percent")
    # Only forwarded when given, so the report keeps its own default (3 years).
    years = {} if args.years is None else {"years": args.years}
    symbol = (args.symbol if args.symbol is not None else s.regime_symbol).strip().upper()
    if not symbol:      # a blank flag stopped above, so this one came from .env
        parser.error("REGIME_SYMBOL must not be empty")
    # The load can fail in ways the checks above cannot see (an unknown ticker,
    # a truncated pickle); one line, not a traceback. Exception, not
    # BaseException: Ctrl-C still interrupts.
    try:
        report = run_phase0_report(
            symbol=symbol,
            window=s.regime_window if args.window is None else args.window,
            k=s.regime_k if args.k is None else args.k,
            bull_thresh=s.regime_bull_thresh,
            bear_thresh=s.regime_bear_thresh,
            fee_pct=fee_pct,
            slippage_pct=slippage_pct,
            mode=s.regime_mode,
            **years,
        )
    except Exception as error:
        print(f"regime-cli: could not build the report for {symbol}: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(report)


if __name__ == "__main__":
    main()
