"""run_phase0_report (app/services/regime.py) names the window and the costs in its header.

regime-cli takes --window, --fee-pct and --slippage-pct, each overriding .env
for one run, but the header printed only the symbol and k (or the thresholds):
two reports with different matrices and different "With cost" lines carried
the same header. load_or_fetch is monkeypatched, so no snapshot is read and
nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import run_phase0_report


def _serve(monkeypatch, rows: int = 400) -> None:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    frame = pd.DataFrame({"Close": closes},
                         index=pd.date_range("2020-01-01", periods=rows, freq="D"))
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))


def _window_line(report: str) -> str:
    found = [ln for ln in report.splitlines() if ln.startswith("Window: ")]
    assert len(found) == 1
    return found[0]


def test_the_header_names_the_window_and_both_cost_rates(monkeypatch):
    _serve(monkeypatch)

    out = run_phase0_report(symbol="X", window=30, fee_pct=0.1, slippage_pct=0.2)

    assert _window_line(out) == ("Window: 30 days  |  Costs in the with-cost run: "
                                 "0.1% fee + 0.2% slippage per fill")
    lines = out.splitlines()
    # directly under the Labelling line, which is unchanged
    assert lines[lines.index("Labelling: zscore (k=0.5)") + 1] == _window_line(out)


def test_the_header_names_them_in_absolute_mode_too(monkeypatch):
    _serve(monkeypatch)

    out = run_phase0_report(symbol="X", window=30, fee_pct=0.1, slippage_pct=0.2,
                            mode="absolute", bull_thresh=0.001, bear_thresh=-0.001)

    assert "Labelling: absolute (bull>=0.001, bear<=-0.001)" in out
    assert "Window: 30 days" in _window_line(out)
    assert "0.1% fee + 0.2% slippage" in _window_line(out)


def test_two_runs_with_different_settings_no_longer_share_a_header(monkeypatch):
    _serve(monkeypatch)

    default = _window_line(run_phase0_report(symbol="X"))
    other = _window_line(run_phase0_report(symbol="X", window=10, fee_pct=0, slippage_pct=0))

    assert "Window: 20 days" in default and "0.3% fee + 0.5% slippage" in default
    assert "Window: 10 days" in other and "0% fee + 0% slippage" in other


def test_a_report_that_scored_no_day_still_names_its_window(monkeypatch):
    _serve(monkeypatch, rows=40)

    out = run_phase0_report(symbol="X", window=30)

    assert "no scored day" in out
    assert "Window: 30 days" in _window_line(out)
