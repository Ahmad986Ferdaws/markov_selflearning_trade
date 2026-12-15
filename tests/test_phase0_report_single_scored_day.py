"""run_phase0_report (app/services/regime.py) when the backtest scores exactly one day.

walk_forward_backtest returns its all-zero result for zero scored steps AND for
one. The report assumed zero, so a history with a single scored day was told it
had "no scored day — only 42 of 61 days could be labelled ... needs at least 10
labelled days", a line that refutes itself. One scored day now has its own
line; the two zero-step messages are unchanged. load_or_fetch is monkeypatched,
so no snapshot is read and nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.regime import run_phase0_report, walk_forward_backtest

ONE_DAY = ("Backtest: only 1 scored day — a Sharpe and a drawdown need at least 2; "
           "use a longer history or a shorter window")


def _history(n_returns: int) -> pd.DataFrame:
    """A seeded random-walk Close frame with `n_returns` daily returns."""
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, n_returns + 1))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=n_returns + 1, freq="D"))


def _report(monkeypatch, frame: pd.DataFrame, window: int) -> str:
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))
    return run_phase0_report(symbol="X", window=window)


@pytest.mark.parametrize("n_returns, window", [(61, 20), (100, 90)])
def test_a_single_scored_day_is_reported_as_one_day_not_as_none(monkeypatch, n_returns, window):
    frame = _history(n_returns)
    assert len(walk_forward_backtest(frame, window=window).returns) == 1     # the premise

    out = _report(monkeypatch, frame, window)

    assert ONE_DAY in out.splitlines()
    assert "no scored day" not in out
    assert "Sharpe:" not in out


def test_one_labelled_day_fewer_scores_nothing_and_still_names_the_window(monkeypatch):
    frame = _history(100)
    assert len(walk_forward_backtest(frame, window=91).returns) == 0         # the premise

    out = _report(monkeypatch, frame, window=91)

    assert "no scored day — only 10 of 100 days could be labelled with window=91" in out
    assert "only 1 scored day" not in out


def test_one_return_fewer_scores_nothing_and_still_names_min_train(monkeypatch):
    frame = _history(60)
    assert len(walk_forward_backtest(frame).returns) == 0                    # the premise

    out = _report(monkeypatch, frame, window=20)

    assert "no scored day — 60 daily returns; the walk-forward needs more than min_train=60" in out
    assert "only 1 scored day" not in out
