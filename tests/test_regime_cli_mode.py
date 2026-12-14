"""regime-cli honours REGIME_MODE (app/cli/regime.py, app/services/regime.py).

.env.example documents REGIME_MODE for the Phase 0 report, but regime-cli never
forwarded it and walk_forward_backtest hard-coded mode="zscore", so
REGIME_MODE=absolute was ignored and the report warned that the thresholds were
IGNORED in zscore mode - advice a CLI user could not follow. The mode now
reaches every labelling call and the report names the rule it used.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.cli import regime as cli
from app.config import Settings
from app.services import data_cache
from app.services.regime import run_phase0_report, walk_forward_backtest


def _history(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _regime_mix_line(report: str) -> str:
    [line] = [ln for ln in report.splitlines() if ln.startswith("Regime mix:")]
    return line


def test_regime_cli_forwards_regime_mode_from_settings(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    settings = Settings(_env_file=None, regime_mode="absolute")
    monkeypatch.setattr(cli, "run_phase0_report", recorder)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    cli.main([])

    [kwargs] = calls
    assert kwargs["mode"] == "absolute"


def test_absolute_mode_report_says_so_and_labels_differently_from_zscore(monkeypatch):
    frame = _history()
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))

    absolute = run_phase0_report(symbol="X", mode="absolute",
                                 bull_thresh=0.001, bear_thresh=-0.001)
    zscore = run_phase0_report(symbol="X", mode="zscore")

    assert "Labelling: absolute (bull>=0.001, bear<=-0.001)" in absolute
    assert "Labelling: zscore (k=0.5)" in zscore
    assert _regime_mix_line(absolute) != _regime_mix_line(zscore)


def test_walk_forward_backtest_refuses_an_unknown_mode():
    with pytest.raises(ValueError, match="'zscore' or 'absolute', got 'zcore'"):
        walk_forward_backtest(_history(), mode="zcore")
