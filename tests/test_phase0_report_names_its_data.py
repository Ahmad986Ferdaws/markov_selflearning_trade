"""run_phase0_report (app/services/regime.py) prints where its data came from.

The report only logged the source at INFO, which the default logging level
never shows, so a report built from a live pull (an unpinned symbol) looked
exactly like one built from the pinned snapshot. It now prints the source and
the first 12 characters of the close-series hash, as evaluate-cli does.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is
downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import run_phase0_report


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _serve(monkeypatch, frame: pd.DataFrame, source: str = "cache:X") -> None:
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, source))


def test_the_report_prints_the_data_source_and_the_hash_of_the_frame_it_used(monkeypatch):
    frame = _history()
    _serve(monkeypatch, frame)

    lines = run_phase0_report(symbol="X").splitlines()

    assert lines[0] == "=== Phase 0 Regime Report: X ==="
    assert lines[1] == "Data: cache:X"
    assert lines[2] == f"Data hash: {data_cache.history_hash(frame)[:12]}"
    assert len(lines[2]) == len("Data hash: ") + 12


def test_a_live_pull_is_named_as_such(monkeypatch):
    _serve(monkeypatch, _history(), source="live:yfinance")

    assert "Data: live:yfinance" in run_phase0_report(symbol="X").splitlines()


def test_changing_one_close_changes_the_hash_line(monkeypatch):
    frame = _history()
    _serve(monkeypatch, frame)
    before = [ln for ln in run_phase0_report(symbol="X").splitlines() if ln.startswith("Data hash: ")]

    changed = frame.copy()
    changed.iloc[123, 0] += 0.01
    _serve(monkeypatch, changed)
    after = [ln for ln in run_phase0_report(symbol="X").splitlines() if ln.startswith("Data hash: ")]

    assert len(before) == len(after) == 1
    assert before != after


def test_the_short_history_report_names_its_data_too(monkeypatch):
    frame = _history(40)
    _serve(monkeypatch, frame)

    out = run_phase0_report(symbol="X")

    assert "no scored day" in out
    assert f"Data hash: {data_cache.history_hash(frame)[:12]}" in out.splitlines()
