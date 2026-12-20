"""Two-leg cash-and-holdings ledger — the only P&L source in this framework.

The banned shortcut `position * posterior_spread.diff() / spread_std` is not
implemented anywhere: a drifting posterior beta re-prices yesterday's spread
with today's hedge ratio, booking P&L no trader could have earned. Here P&L
exists only as (cash + shares * price) of two REAL legs, marked at closes,
with fills at the NEXT bar's open after each signal.

Execution timeline enforced structurally:
    signal from bar t  ->  target holdings queued  ->  filled at open(t+1)
so bar-t information can never touch bar-t P&L. (Tested, not just asserted.)

Costs — charged on actually TRADED notional per leg, never on signal flips:
    commission_bps + half_spread_bps + slippage_bps  per side,
    borrow_bps_pa on short-leg notional per bar (annual rate / bars_per_year —
    exact for daily bars; set bars_per_year for other frequencies),
    financing on negative cash (financing_bps_pa) per bar.

Sizing (log-price model default): the signal implies dollar exposures
    L1 = sign * gross/(1+abs(beta)),  L2 = -beta * L1
translated to SHARES at the fill price. Gross normalization documented:
|L1| + |L2| = min(gross_target, max_gross) at each fill; between fills the
marked gross moves with prices. For the level model, beta is a share ratio and
is translated directly to shares (s2 = -beta * s1).

Hedge-management modes: FREEZE (beta fixed for the trade's life) or REHEDGE
(re-target when |beta_now - beta_at_last_fill| > rehedge_threshold). Both charge
full turnover costs on every share change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from .strategy import Decision, Position


class PriceModel(Enum):
    LOG = "log"      # beta is an elasticity -> dollar exposures -> shares
    LEVEL = "level"  # beta is a share ratio -> shares directly


class HedgeMode(Enum):
    FREEZE = "freeze"
    REHEDGE = "rehedge"


def _nonnegative(value: object, name: str, *, positive: bool = False) -> float:
    """Validate a cost or sizing scalar and return it as a plain Python float.

    numpy scalars are accepted but never kept (same pattern as
    kalman.core._finite_real): a narrow integer such as np.int8 wraps when
    the three per-side costs are summed, and a np.float32 capital would keep
    the whole cash series in float32 under NEP 50.
    """
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))):
        raise ValueError(f"{name} must be a real number")
    try:
        number = float(value)
        valid = np.isfinite(number) and (number > 0 if positive else number >= 0)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'nonnegative'}")
    return number


@dataclass
class CostConfig:
    commission_bps: float = 1.0
    half_spread_bps: float = 2.0
    slippage_bps: float = 2.0
    borrow_bps_pa: float = 25.0
    financing_bps_pa: float = 0.0
    bars_per_year: int = 252

    def __post_init__(self) -> None:
        for name in ("commission_bps", "half_spread_bps", "slippage_bps",
                     "borrow_bps_pa", "financing_bps_pa"):
            setattr(self, name, _nonnegative(getattr(self, name), name))
        if (isinstance(self.bars_per_year, (bool, np.bool_))
                or not isinstance(self.bars_per_year, (int, np.integer))
                or self.bars_per_year <= 0):
            raise ValueError("bars_per_year must be a positive integer")
        self.bars_per_year = int(self.bars_per_year)   # a grid's np.int64 becomes a plain int
        _nonnegative(self.per_side_bps, "total per-side cost")

    @property
    def per_side_bps(self) -> float:
        return self.commission_bps + self.half_spread_bps + self.slippage_bps


@dataclass
class LedgerConfig:
    capital: float = 100_000.0
    gross_target: float = 100_000.0       # |L1| + |L2| at entry
    max_gross: float = 200_000.0          # caps the target gross at each fill (2x capital default);
                                          # not re-applied as prices move
    price_model: PriceModel = PriceModel.LOG
    hedge_mode: HedgeMode = HedgeMode.FREEZE
    rehedge_threshold: float = 0.10       # |beta - beta at the last fill| to re-target
    costs: CostConfig = field(default_factory=CostConfig)

    def __post_init__(self) -> None:
        for name in ("capital", "max_gross"):
            setattr(self, name, _nonnegative(getattr(self, name), name, positive=True))
        for name in ("gross_target", "rehedge_threshold"):
            setattr(self, name, _nonnegative(getattr(self, name), name))
        if not isinstance(self.price_model, PriceModel) or not isinstance(self.hedge_mode, HedgeMode):
            raise ValueError("price_model and hedge_mode must use their enum values")
        if not isinstance(self.costs, CostConfig):
            raise ValueError("costs must be CostConfig")
        self.costs.__post_init__()


@dataclass
class LedgerRow:
    """One bar of the audit trail (executed state, marked at close)."""

    t: int
    obs_ts: object
    exec_ts: object | None      # when today's fills (from t-1 signal) executed
    s1: float                   # shares leg 1 AFTER today's fill
    s2: float
    cash: float
    equity: float               # cash + s1*c1 + s2*c2 (close marks)
    gross: float
    net: float
    turnover: float             # |traded notional| this bar (both legs)
    costs: float                # all costs charged this bar
    fill_reason: str


def _target_shares(pos: Position, beta: float, o1: float, o2: float,
                   cfg: LedgerConfig) -> tuple[float, float]:
    """Translate a residual position + hedge ratio into explicit shares of
    both legs at the fill prices."""
    if pos is Position.FLAT:
        return 0.0, 0.0
    sign = 1.0 if pos is Position.LONG_RESIDUAL else -1.0
    gross = min(cfg.gross_target, cfg.max_gross)
    if cfg.price_model is PriceModel.LOG:
        # elasticity hedge: dlogP1 = beta * dlogP2, so dollar P&L offsets when
        # notional2 = |beta| * notional1. Normalized to |L1| + |L2| = gross.
        # (Review found the old 50/50 split used only sign(beta) — a
        # dollar-neutral hedge that made the tracked beta MAGNITUDE irrelevant,
        # so dynamic-vs-static hedge ratios were never actually compared.)
        b = abs(beta)
        l1 = sign * gross / (1.0 + b)
        l2 = -beta * l1
        return l1 / o1, l2 / o2
    # LEVEL: beta is a share ratio; scale so gross notional == gross target
    s1_unit, s2_unit = 1.0, -beta
    unit_gross = abs(s1_unit) * o1 + abs(s2_unit) * o2
    k = gross / unit_gross if unit_gross > 0 else 0.0
    return sign * k * s1_unit, sign * k * s2_unit


def run_ledger(index: pd.DatetimeIndex,
               open1: np.ndarray, open2: np.ndarray,
               close1: np.ndarray, close2: np.ndarray,
               decisions: list[Decision],     # strategy.Decision per bar
               betas: np.ndarray,             # posterior beta per bar (for sizing at NEXT open)
               cfg: LedgerConfig) -> pd.DataFrame:
    """Execute decisions with a strict one-bar lag and account both legs.

    decisions[t] and betas[t] are information available AFTER bar t's close;
    they are consumed at bar t+1's open — never earlier.
    """
    n = len(index)
    if n == 0:
        raise ValueError("run_ledger: no bars to account")
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans or
            not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError("run_ledger: timestamps must be unique and chronological")
    if not (len(open1) == len(open2) == len(close1) == len(close2)
            == len(decisions) == len(betas) == n):
        raise ValueError("run_ledger: input lengths misaligned")  # survives -O

    cfg.__post_init__()
    for name, values in (("open1", open1), ("open2", open2), ("close1", close1),
                         ("close2", close2), ("betas", betas)):
        raw = np.asarray(values)
        if raw.ndim != 1 or raw.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be a real one-dimensional array")
        if name.startswith("open"):
            if np.isinf(raw).any():
                raise ValueError(f"{name} contains infinite fill prices")
        elif name == "betas":
            # hedge ratios, not closes: zero or negative is fine, non-finite is not
            if not np.isfinite(raw).all():
                raise ValueError("betas must be finite")
        elif not np.isfinite(raw).all() or (name.startswith("close") and (raw <= 0).any()):
            raise ValueError(f"{name} cannot support finite positive close accounting")
    if any(not isinstance(d.target, Position) for d in decisions):
        raise ValueError("decisions must have Position targets")

    c = cfg.costs
    per_side = c.per_side_bps / 1e4
    borrow_bar = c.borrow_bps_pa / 1e4 / c.bars_per_year
    fin_bar = c.financing_bps_pa / 1e4 / c.bars_per_year

    s1 = s2 = 0.0
    cash = cfg.capital
    cur_pos = Position.FLAT
    beta_entry = 0.0
    rows: list[LedgerRow] = []

    for t in range(n):
        turnover = costs = 0.0
        exec_ts = None
        reason = ""

        # ---- execute yesterday's decision at TODAY's open ------------------
        if t > 0:
            d = decisions[t - 1]
            b_signal = float(betas[t - 1])            # info from bar t-1 only
            want = d.target
            # re-target on a position change, or (REHEDGE only) once the hedge
            # ratio has drifted past the threshold since the last fill
            retarget = want is not cur_pos or (
                want is not Position.FLAT and cfg.hedge_mode is HedgeMode.REHEDGE
                and abs(b_signal - beta_entry) > cfg.rehedge_threshold)
            if retarget:
                o1, o2 = float(open1[t]), float(open2[t])
                if np.isfinite(o1) and np.isfinite(o2) and o1 > 0 and o2 > 0:
                    beta_use = b_signal
                    t1, t2 = _target_shares(want, beta_use, o1, o2, cfg)
                    dn1, dn2 = (t1 - s1) * o1, (t2 - s2) * o2
                    turnover = abs(dn1) + abs(dn2)
                    costs += turnover * per_side
                    cash -= dn1 + dn2 + turnover * per_side
                    s1, s2 = t1, t2
                    cur_pos = want
                    # commit the hedge reference ONLY on a successful fill —
                    # committing it in the decision block desynced REHEDGE
                    # bookkeeping whenever a fill was missed (review finding 7)
                    beta_entry = b_signal
                    exec_ts = index[t]
                    reason = f"fill:{d.reason}"
                # else: missed fill — position AND beta_entry unchanged; the
                # want != cur_pos path retries at the next bar's open.

        # ---- per-bar carrying costs (charged on today's close marks) -------
        c1, c2 = float(close1[t]), float(close2[t])
        short_notional = max(0.0, -s1 * c1) + max(0.0, -s2 * c2)
        carry = short_notional * borrow_bar + max(0.0, -cash) * fin_bar
        cash -= carry
        costs += carry

        equity = cash + s1 * c1 + s2 * c2
        gross = abs(s1 * c1) + abs(s2 * c2)
        if not np.isfinite([cash, equity, gross, costs, turnover]).all():
            raise ValueError(f"non-finite ledger accounting at bar {t}")
        if equity <= 0:
            raise ValueError(f"run_ledger: equity is {equity:.2f} at bar {t}: the account is "
                             "wiped out and returns on a non-positive base are undefined")
        rows.append(LedgerRow(t, index[t], exec_ts, s1, s2, cash, equity,
                              gross, s1 * c1 + s2 * c2, turnover, costs, reason))

    df = pd.DataFrame([r.__dict__ for r in rows]).set_index("obs_ts")
    df["ret"] = df["equity"].pct_change(fill_method=None).fillna(0.0)
    return df
