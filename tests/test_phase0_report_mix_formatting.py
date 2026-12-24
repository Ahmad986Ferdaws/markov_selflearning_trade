"""run_phase0_report (app/services/regime.py) prints the forecast and the regime mix as rounded figures.

Two lines of the report were raw dict reprs: "p_next={'bull': 0.0, 'bear':
0.8235294117647058, ...}" and "Regime mix: {'sideways': 0.7091787439613526,
...}", between a transition matrix printed at four decimals and a stationary
line at four decimals. They now use the stationary line's format (state order,
four decimals) and evaluate-cli's mix format (the mix's own order, one-decimal
percent). The first test reads the committed BTC-USD snapshot through
load_or_fetch's monkeypatched stand-in; nothing is downloaded or written.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import run_phase0_report

PINNED = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "BTC-USD_3y.pkl"


def _serve(monkeypatch, frame: pd.DataFrame) -> None:
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "cache:pinned"))


def _line(report: str, prefix: str) -> str:
    [line] = [ln for ln in report.splitlines() if ln.startswith(prefix)]
    return line


def test_the_pinned_btc_report_prints_both_lines_as_rounded_figures(monkeypatch):
    _serve(monkeypatch, pd.read_pickle(PINNED))

    report = run_phase0_report("BTC-USD", window=30, k=0.2)

    feature = _line(report, "Current regime feature: ")
    mix = _line(report, "Regime mix: ")
    assert feature == ("Current regime feature: state=bear, "
                       "p_next: bull=0.0000, bear=0.8235, sideways=0.1765")
    assert mix == "Regime mix: sideways=70.9%, bull=20.9%, bear=8.2%"
    for line in (feature, mix):
        assert "{" not in line and "'" not in line
        assert not re.search(r"\.\d{5,}", line)      # nothing beyond four decimals


def test_the_forecast_is_listed_in_state_order_like_the_stationary_line(monkeypatch):
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 400))
    _serve(monkeypatch, pd.DataFrame(
        {"Close": closes}, index=pd.date_range("2020-01-01", periods=400, freq="D")))

    lines = run_phase0_report("X", window=5, k=0.3).splitlines()

    stationary = lines[lines.index("Stationary distribution:") + 1]
    feature = _line("\n".join(lines), "Current regime feature: ")
    pattern = r"bull=\d\.\d{4}, bear=\d\.\d{4}, sideways=\d\.\d{4}"
    assert re.fullmatch(pattern, stationary)
    assert re.fullmatch(r"Current regime feature: state=(bull|bear|sideways), p_next: " + pattern,
                        feature)
    shares = [float(x) for x in re.findall(r"=(\d\.\d{4})", feature)]
    assert abs(sum(shares) - 1.0) < 2e-4


def test_the_mix_shares_add_up_to_the_whole(monkeypatch):
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, 400))
    _serve(monkeypatch, pd.DataFrame(
        {"Close": closes}, index=pd.date_range("2020-01-01", periods=400, freq="D")))

    mix = _line(run_phase0_report("X", window=5, k=0.3), "Regime mix: ")

    assert re.fullmatch(r"Regime mix: \w+=\d+\.\d%(, \w+=\d+\.\d%){1,2}", mix)
    assert abs(sum(float(x) for x in re.findall(r"=(\d+\.\d)%", mix)) - 100.0) < 0.2
