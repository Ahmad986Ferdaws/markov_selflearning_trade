"""run_phase0_report (app/services/regime.py) warns about ignored thresholds once per report.

In zscore mode the bull/bear thresholds are inert and the labelling rule says
so in a warning. One report reached that rule four times (define_states,
regime_feature, and the backtest with and without costs), and regime-cli always
forwards REGIME_BULL_THRESH / REGIME_BEAR_THRESH, so a custom pair printed the
same warning four times. The report now hands the defaults to the three later
calls; the thresholds change nothing in zscore mode, so no figure moves.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is
downloaded.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import run_phase0_report, walk_forward_backtest

LOGGER = "app.services.regime"


def _serve(monkeypatch, rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    frame = pd.DataFrame({"Close": closes},
                         index=pd.date_range("2020-01-01", periods=rows, freq="D"))
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))
    return frame


def _warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.name == LOGGER and r.levelno >= logging.WARNING]


def test_custom_thresholds_in_zscore_mode_warn_once_and_change_nothing(monkeypatch, caplog):
    _serve(monkeypatch)
    default_report = run_phase0_report("X")

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        report = run_phase0_report("X", bull_thresh=0.03, bear_thresh=-0.03)

    [record] = _warnings(caplog)
    assert "IGNORED in zscore mode" in record.getMessage()
    assert "0.03/-0.03" in record.getMessage()      # the caller's values, not the defaults
    assert report == default_report
    assert "--- Backtest (walk-forward, no lookahead) ---" in report


def test_default_thresholds_do_not_warn(monkeypatch, caplog):
    _serve(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        run_phase0_report("X")

    assert _warnings(caplog) == []


def test_absolute_mode_uses_the_callers_thresholds_and_does_not_warn(monkeypatch, caplog):
    frame = _serve(monkeypatch)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        report = run_phase0_report("X", mode="absolute", bull_thresh=0.03, bear_thresh=-0.03)
        narrow = run_phase0_report("X", mode="absolute", bull_thresh=0.001, bear_thresh=-0.001)

    assert _warnings(caplog) == []
    assert "Labelling: absolute (bull>=0.03, bear<=-0.03)" in report.splitlines()
    # the caller's pair still reaches the backtest in absolute mode: at the
    # default +/-0.02 this history never labels a bull day, at +/-0.001 it does
    bt = walk_forward_backtest(frame, mode="absolute", bull_thresh=0.001, bear_thresh=-0.001,
                               fee_pct=0.3, slippage_pct=0.5)
    assert (bt.states == "bull").any()
    assert "never held a position" in report
    assert "never held a position" not in narrow
    assert f"With cost — Sharpe: {bt.annual_sharpe:.3f}, " in narrow
