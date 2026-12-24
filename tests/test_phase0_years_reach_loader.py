"""run_phase0_report (app/services/regime.py) loads the history length it was asked for.

`regime-cli --years 20` exists to report on the 20-year pinned snapshots. Every
Phase 0 test stand-in for the loader ignored the `years` it was handed, so
calling `load_or_fetch(symbol)` without it (the 3-year snapshot, whatever was
asked) left the suite green. These tests record what the loader receives.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is
downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.cli import regime as cli
from app.config import Settings
from app.services import data_cache
from app.services.regime import run_phase0_report


@pytest.fixture
def loads(monkeypatch):
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 200))
    frame = pd.DataFrame({"Close": closes},
                         index=pd.date_range("2020-01-01", periods=200, freq="D"))
    recorded: list[tuple[str, int]] = []

    def loader(symbol, years=3, **kwargs):
        recorded.append((symbol, years))
        return frame, f"cache:{symbol}_{years}y.pkl"

    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch", loader)
    return recorded


def test_the_report_asks_the_loader_for_the_years_it_was_given(loads):
    report = run_phase0_report(symbol="SPY", years=20)

    assert loads == [("SPY", 20)]
    assert "Data: cache:SPY_20y.pkl" in report.splitlines()


def test_the_default_is_three_years(loads):
    report = run_phase0_report(symbol="SPY")

    assert loads == [("SPY", 3)]
    assert "Data: cache:SPY_3y.pkl" in report.splitlines()


def test_regime_cli_years_reaches_the_loader_and_the_data_line(loads, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    cli.main(["--symbol", "spy", "--years", "20"])

    assert loads == [("SPY", 20)]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "=== Phase 0 Regime Report: SPY ==="
    assert "Data: cache:SPY_20y.pkl" in out
