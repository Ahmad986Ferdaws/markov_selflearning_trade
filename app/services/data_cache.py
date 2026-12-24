"""Reproducibility: pin the input data, hash it, persist run records.

yfinance is revisable and a rolling "3y" window shifts every day, so two runs on
"the same" symbol can differ. Snapshotting the pulled history (and hashing it)
makes a run byte-reproducible and lets a result name the exact data it came from.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.regime import fetch_daily_history

CACHE_DIR = Path("data/snapshots")
RESULTS_DIR = Path("results")


def history_hash(history: pd.DataFrame) -> str:
    """Stable sha256 of the close series (values + dates), float-noise resistant."""
    closes = history["Close"] if "Close" in history.columns else history.squeeze()
    if isinstance(closes, pd.DataFrame):
        # squeeze() hands a multi-column frame back unchanged; zipping a frame
        # walks its column LABELS, so the hash would cover no price at all.
        raise ValueError("history_hash needs a Close column or a single-column frame")
    closes = closes.astype(float).round(8)
    blob = "|".join(f"{d}:{v}" for d, v in zip(closes.index.astype(str), closes.astype(str)))
    return hashlib.sha256(blob.encode()).hexdigest()


def snapshot_path(symbol: str, years: int = 3, cache_dir: Path | str = CACHE_DIR) -> Path:
    """Where the pinned history for (symbol, years) lives — the one naming rule."""
    return Path(cache_dir) / f"{symbol.replace('/', '_')}_{years}y.pkl"


def _require_pinnable(history: pd.DataFrame, symbol: str) -> None:
    """Refuse a pull that must not replace a pinned snapshot.

    evaluate() refuses a missing or non-positive close too, but only after the
    pull has been written over the pin. Checked here, on its own (evaluation
    imports this module, so its validator cannot be imported back).
    """
    if not isinstance(history, pd.DataFrame) or history.empty:
        problem = "the frame is empty"
    elif "Close" not in history.columns:
        problem = "there is no Close column"
    elif not isinstance(history.index, pd.DatetimeIndex) or history.index.hasnans:
        problem = "the index is not a DatetimeIndex without missing dates"
    elif not history.index.is_unique or not history.index.is_monotonic_increasing:
        problem = "the dates are not unique and increasing"
    elif not isinstance(history["Close"], pd.Series) or history["Close"].dtype.kind not in "iuf":
        problem = "Close is not one numeric column"
    else:
        closes = history["Close"].to_numpy(dtype=float)
        if np.isfinite(closes).all() and (closes > 0).all():
            return
        problem = "every Close must be finite and positive"
    raise ValueError(f"refusing to pin the pull for {symbol}: {problem}")


def _utc_today() -> date:
    """Today's UTC date: the first day whose daily bar is not settled yet."""
    return datetime.now(timezone.utc).date()


def load_or_fetch(
    symbol: str,
    years: int = 3,
    refresh: bool = False,
    cache_dir: Path | str = CACHE_DIR,
) -> tuple[pd.DataFrame, str]:
    """Return (history, source). Uses a local snapshot unless refresh=True.

    Pin once, reuse forever — so the "official" result is reproducible. Pass
    refresh=True (or delete the snapshot) to re-pull fresh data.

    A new pin ends at the last completed UTC day: a bar dated today or later is
    still moving, so it is dropped before the pull is written. A pull with no
    settled bar is refused. Cached reads are returned as they were pinned.
    """
    cache_dir = Path(cache_dir)
    path = snapshot_path(symbol, years, cache_dir)
    if path.exists() and not refresh:
        return pd.read_pickle(path), f"cache:{path}"
    history = fetch_daily_history(symbol, years=years)
    _require_pinnable(history, symbol)
    # The dates are increasing, so the last row decides. Slice only when it is
    # unsettled: a settled pull is pickled exactly as it was fetched. (Read the
    # last date from .array: index[-1] fills a cache that changes the pickle.)
    today = _utc_today()
    if history.index.array[-1].date() >= today:
        history = history.loc[[stamp.date() < today for stamp in history.index]]
        if history.empty:
            raise ValueError(f"refusing to pin the pull for {symbol}: no settled daily bar")
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Same shape as atomic_write_text below: write next to the pin, rename onto
    # it. An interrupted write leaves the old pin, never a truncated pickle.
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        history.to_pickle(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return history, f"fetched:{symbol} ({years}y) -> {path}"


def atomic_write_text(path: Path | str, text: str) -> Path:
    """Write `text` to `path` atomically, with a plainly created file's mode.

    The temporary is created with os.open(..., 0o666) so the kernel applies
    the process umask at creation (0o644 under the usual 022) — not
    NamedTemporaryFile's owner-only 0o600, which survives the rename, and
    without touching the process-wide umask (an os.umask(0)/restore pair is
    a race for every other thread). The rename is atomic; a failed write
    leaves the destination untouched.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(64):
        temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            break
        except FileExistsError:
            continue
    else:  # pragma: no cover - 64 uuid collisions
        raise OSError(f"could not create a temporary file next to {path}")
    try:
        try:
            f = os.fdopen(fd, "w", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise
        with f:
            f.write(text)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def _legacy_record_path(results_dir: Path, report) -> Path | None:
    """The pre-content-addressing name `{symbol}_{data_hash[:8]}.json`, if it
    stays inside results_dir (the old naming did not sanitize the symbol)."""
    data_hash = getattr(report, "data_hash", "") or "nohash"
    candidate = results_dir / f"{report.symbol.replace('/', '_')}_{data_hash[:8]}.json"
    try:
        # a symlinked legacy file pointing outside is not ours to touch; a NUL
        # byte or an over-long name raises here (ValueError / ENAMETOOLONG) and
        # simply means "no legacy record"
        if candidate.resolve().parent != results_dir.resolve() or not candidate.exists():
            return None
    except (OSError, ValueError):
        return None
    return candidate


def save_run_record(report, results_dir: Path | str = RESULTS_DIR) -> Path:
    """Persist by complete report content, preserving distinct runs on the same data.

    Existing historical data-hash filenames are never overwritten. Identical
    reports reuse one path; changed metrics/policies produce separate evidence.
    A legacy `{symbol}_{data_hash[:8]}.json` record whose JSON is value-identical
    to the report is reused (touched) rather than duplicated under the new
    name — so `make eval` on a fresh clone no longer dirties results/ with a
    second copy of the committed receipt.
    """
    payload = json.dumps(asdict(report), indent=2, sort_keys=True, allow_nan=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    symbol = re.sub(r"[^A-Za-z0-9_-]", "_", report.symbol)[:80] or "symbol"
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{symbol}_{digest}.json"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"existing content-addressed record differs: {path}")
        # diagnose-cli selects the latest run by mtime, including replays.
        path.touch()
        return path
    legacy = _legacy_record_path(results_dir, report)
    if legacy is not None and legacy != path:
        try:
            # strict: the legacy JSON re-serialised canonically must equal the
            # new payload byte for byte (so 1 vs 1.0 or true vs 1 do not match)
            canonical = json.dumps(json.loads(legacy.read_text(encoding="utf-8")),
                                   indent=2, sort_keys=True, allow_nan=False)
            same = canonical == payload
        except (OSError, ValueError):
            same = False   # unreadable or not JSON: leave it alone, write the new record
        if same:
            legacy.touch()
            return legacy
    return atomic_write_text(path, payload)
