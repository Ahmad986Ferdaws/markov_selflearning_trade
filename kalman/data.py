"""Data layer: validation, adapters, and seeded synthetic generators.

Validation is fail-loud: unsorted, duplicated, non-positive, or misaligned
price data is REJECTED before it can reach a filter. Missing interior values
are surfaced explicitly — never forward/backward filled here, and backward
filling is banned everywhere. Consumers differ on a missing close:
`run_pair_filter` treats a NaN close on the first (y) leg as a predict-only
step and `qualify_pair` drops the bar, while `walk_forward` and the ledger
(`run_ledger`, so `backtest` too) refuse a pair that has one.

Real data enters through `load_pair_from_snapshots` (this repo's pinned
yfinance pickles — reproducible offline) or `load_pair_csv` (documented
adapter: two CSV/Parquet files with a datetime index and Open/Close columns).
CSV works out of the box; a .parquet/.pq file needs pyarrow or fastparquet,
which are not project dependencies. Both loaders need the two legs to share at
least 250 timestamps (`align_pair`'s default `min_overlap`, which neither
loader lets the caller change), otherwise 'pair overlap too short: N < 250'.

Synthetic generators are SEEDED and return their ground truth so tests can
verify recovery instead of eyeballing it. Synthetic results are never
presented as empirical performance.
"""

from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLS = ("Open", "Close")
# A ticker as the pinned snapshots spell it (SPY, BTC-USD, EURUSD=X, BRK.B,
# ^GSPC). No path separator and no leading dot, so a symbol can never name a
# file outside the snapshot directory.
SYMBOL_PATTERN = re.compile(r"[A-Za-z0-9^][A-Za-z0-9.=^-]*")


@dataclass
class PairData:
    """Validated, aligned pair. close/open are level prices; the model layer
    decides level vs log representation explicitly."""

    p1: pd.DataFrame     # columns Open, Close — instrument 1 (the y series)
    p2: pd.DataFrame     # columns Open, Close — instrument 2 (the hedge)
    name1: str
    name2: str

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.p1.index

    def __len__(self) -> int:
        return len(self.p1)


def _validate_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if not df.columns.is_unique:
        raise ValueError(f"{name}: duplicate columns")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{name}: index must be a DatetimeIndex")
    if df.index.hasnans:
        raise ValueError(f"{name}: missing timestamps")
    if df.index.has_duplicates:
        raise ValueError(f"{name}: duplicate timestamps")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{name}: timestamps not sorted ascending")
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    raw = df[list(REQUIRED_COLS)]
    for col in REQUIRED_COLS:
        kind = raw[col].dtype.kind
        if kind in "bc":                  # a bool or complex column is never a price
            raise ValueError(f"{name}: prices must be real numeric values")
        # A numeric dtype ('i', 'u', 'f') cannot hide a bool or complex cell, so only
        # object columns get the per-cell scan: Decimal stays accepted, an
        # object-wrapped complex or bool is still rejected.
        if kind == "O" and any(np.iscomplexobj(v) or isinstance(v, (bool, np.bool_))
                               for v in raw[col].to_numpy()):
            raise ValueError(f"{name}: prices must be real numeric values")
    try:
        sub = raw.astype(float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name}: prices must be real numeric values") from error
    if np.isinf(sub.to_numpy()).any():
        raise ValueError(f"{name}: infinite prices present")
    # Test each observed cell: dropna() would hide a bad price whenever the
    # other column in the same row is missing. NaN itself remains explicit.
    if (sub <= 0).any().any():
        raise ValueError(f"{name}: non-positive prices present")
    return sub


def align_pair(p1: pd.DataFrame, p2: pd.DataFrame, name1: str, name2: str,
               min_overlap: int = 250) -> PairData:
    """Validate both legs and inner-join on timestamps. Interior NaNs survive
    and are never filled here: `run_pair_filter` takes a NaN first-leg close as
    a predict-only step and `qualify_pair` drops the bar, while `walk_forward`
    and the ledger refuse the pair. Rows missing from one leg entirely are
    dropped by the join — that is calendar alignment, not imputation."""
    a = _validate_frame(p1, name1)
    b = _validate_frame(p2, name2)
    if (a.index.tz is None) != (b.index.tz is None):
        # pandas intersects a naive and an aware index to nothing, which would
        # surface below as 'overlap too short' although the calendars may match
        raise ValueError(f"{name1}/{name2}: one leg has a tz-aware index and the other a "
                         f"naive one ({a.index.tz} vs {b.index.tz}); localize both the same "
                         f"way before aligning")
    # min_overlap <= 0 would let an empty intersection pass as a 0-bar pair
    if (isinstance(min_overlap, (bool, np.bool_))
            or not isinstance(min_overlap, (int, np.integer)) or min_overlap < 1):
        raise ValueError(f"min_overlap must be an int >= 1, got {min_overlap!r}")
    idx = a.index.intersection(b.index)
    if len(idx) < min_overlap:
        raise ValueError(f"pair overlap too short: {len(idx)} < {min_overlap}")
    return PairData(a.loc[idx], b.loc[idx], name1, name2)


def _read_pinned_frame(f: Path) -> pd.DataFrame:
    """Unpickle one pinned snapshot; a damaged or non-frame file is a ValueError
    that names the file, so callers report it like any other unusable pin."""
    try:
        obj = pd.read_pickle(f)
    except (pickle.UnpicklingError, EOFError, AttributeError, ImportError,
            IndexError, ValueError, TypeError, OverflowError, MemoryError,
            KeyError) as error:
        raise ValueError(f"{f}: not a readable pinned snapshot "
                         f"({type(error).__name__}: {error})") from error
    if not isinstance(obj, pd.DataFrame):
        raise ValueError(f"{f}: pinned snapshot holds a {type(obj).__name__}, "
                         "not a DataFrame")
    return obj


def load_pair_from_snapshots(sym1: str, sym2: str, years: int = 20,
                             snap_dir: str | Path = "data/snapshots") -> PairData:
    """Load a pair from this repo's pinned snapshots (offline, reproducible)."""
    # The symbols and `years` become part of a file path that is then
    # unpickled, so they are validated before any path is built.
    for sym in (sym1, sym2):
        if not isinstance(sym, str) or not SYMBOL_PATTERN.fullmatch(sym):
            raise ValueError(f"not a valid symbol: {sym!r}")
    if (isinstance(years, (bool, np.bool_)) or not isinstance(years, (int, np.integer))
            or years < 1):
        raise ValueError(f"years must be a positive int, got {years!r}")
    d = Path(snap_dir)
    f1, f2 = d / f"{sym1}_{years}y.pkl", d / f"{sym2}_{years}y.pkl"
    missing = [str(f) for f in (f1, f2) if not f.exists()]
    if missing:
        # name every missing file at once, so one re-run fixes both
        raise FileNotFoundError(f"pinned snapshot(s) missing: {', '.join(missing)}")
    return align_pair(_read_pinned_frame(f1), _read_pinned_frame(f2), sym1, sym2)


def load_pair_csv(path1: str | Path, path2: str | Path,
                  name1: str = "P1", name2: str = "P2") -> PairData:
    """CSV/Parquet adapter. Files need a datetime index column named 'Date'
    (or the first column) and Open/Close columns. A .parquet/.pq file needs
    pyarrow or fastparquet, which this project does not install; CSV works out
    of the box. The two files must share at least 250 timestamps
    (`align_pair`'s default `min_overlap`, not adjustable here), otherwise the
    load fails with 'pair overlap too short: N < 250'."""
    def _read(p: str | Path) -> pd.DataFrame:
        p = Path(p)
        df = pd.read_parquet(p) if p.suffix in (".parquet", ".pq") else pd.read_csv(p)
        if not isinstance(df.index, pd.DatetimeIndex):
            if "Date" not in df.columns and df.columns[0] in REQUIRED_COLS:
                raise ValueError(f"{p}: no 'Date' column, and the first column is the price "
                                 f"column {df.columns[0]!r}; load_pair_csv needs a date column")
            date_col = "Date" if "Date" in df.columns else df.columns[0]
            if pd.api.types.is_numeric_dtype(df[date_col]):
                # to_datetime would read numbers as nanoseconds since 1970
                raise ValueError(f"{p}: date column {date_col!r} is numeric; write dates "
                                 "as text such as 2020-01-31")
            try:
                df[date_col] = pd.to_datetime(df[date_col])
            except (ValueError, TypeError) as error:
                # pandas' own message is a multi-line hint naming neither; keep
                # its first line, without the dangling lead-in to the hint
                reason = (str(error).splitlines() or [type(error).__name__])[0]
                reason = reason.removesuffix("You might want to try:").rstrip()
                raise ValueError(f"{p}: date column {date_col!r} holds a value that "
                                 f"is not a date ({reason})") from error
            df = df.set_index(date_col)
        return df
    return align_pair(_read(path1), _read(path2), name1, name2)


# --------------------------------------------------------------------------- #
# Seeded synthetic generators (ground truth returned for tests)
# --------------------------------------------------------------------------- #
def synthetic_pair(n: int = 1500, seed: int = 7,
                   beta0: float = 1.5, beta_drift_sd: float = 0.002,
                   alpha0: float = 0.5, alpha_drift_sd: float = 0.0005,
                   obs_noise_sd: float = 0.08) -> tuple[PairData, pd.DataFrame]:
    """Cointegrated-by-construction pair with a KNOWN drifting beta.

    p2 is a positive random walk (log space); p1 = beta_t*p2 + alpha_t + noise
    in LEVEL space. p2's volatility is deliberately non-trivial: when p2 barely
    moves, [p2, 1] is nearly collinear and alpha/beta are weakly identified —
    a real Kalman limitation the recovery test would otherwise mislabel a bug.
    Returns (PairData, truth) with truth columns beta/alpha.
    """
    rng = np.random.default_rng(seed)
    lp2 = np.cumsum(rng.normal(0.0003, 0.02, n)) + np.log(50.0)
    p2 = np.exp(lp2)
    beta = beta0 + np.cumsum(rng.normal(0.0, beta_drift_sd, n))
    alpha = alpha0 + np.cumsum(rng.normal(0.0, alpha_drift_sd, n))
    p1 = beta * p2 + alpha + rng.normal(0.0, obs_noise_sd, n)
    p1 = np.maximum(p1, 1e-3)
    idx = pd.bdate_range("2015-01-01", periods=n)

    def _frame(px: np.ndarray) -> pd.DataFrame:
        # draws the Open noise from the shared rng: p1 first, then p2, as before
        return pd.DataFrame(
            {"Open": px * (1 + rng.normal(0, 0.0005, n)), "Close": px}, index=idx)

    pair = align_pair(_frame(p1), _frame(p2), "SYN1", "SYN2", min_overlap=10)
    truth = pd.DataFrame({"beta": beta, "alpha": alpha}, index=idx)
    return pair, truth


def synthetic_constant_pair(n: int = 800, seed: int = 11,
                            beta: float = 2.0, alpha: float = 1.0,
                            obs_noise_sd: float = 0.1) -> tuple[PairData, pd.DataFrame]:
    """Constant-state pair: the filter must converge and stay stable."""
    return synthetic_pair(n=n, seed=seed, beta0=beta, beta_drift_sd=1e-12,
                          alpha0=alpha, alpha_drift_sd=1e-12,
                          obs_noise_sd=obs_noise_sd)


def synthetic_trend(n: int = 600, seed: int = 5, level0: float = 100.0,
                    vel0: float = 0.05, vel_sd: float = 0.01,
                    obs_sd: float = 0.5) -> tuple[pd.Series, pd.DataFrame]:
    """Local-linear-trend series with known level/velocity paths."""
    rng = np.random.default_rng(seed)
    vel = vel0 + np.cumsum(rng.normal(0, vel_sd, n))
    level = level0 + np.cumsum(vel)
    y = level + rng.normal(0, obs_sd, n)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return (pd.Series(y, index=idx, name="y"),
            pd.DataFrame({"level": level, "velocity": vel}, index=idx))
