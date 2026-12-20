"""The Phase 0 report's two backtest lines and the backtest's 252-bar annualisation.

Nothing pinned these: running the "No cost" backtest WITH the costs, using 365
instead of 252 in walk_forward_backtest, or dropping the "Sparse cell
warnings:" heading each left the suite green. docs/05's acceptance check says
the cost model must lower Sharpe against a no-cost run. Reads the committed
BTC-USD_3y snapshot through a monkeypatched load_or_fetch; nothing is
downloaded. Header lines are not asserted here.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.services import data_cache
from app.services.regime import run_phase0_report, walk_forward_backtest

PINNED = Path(__file__).resolve().parents[1] / "data" / "snapshots" / "BTC-USD_3y.pkl"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return pd.read_pickle(PINNED)


def _line(report: str, start: str) -> str:
    found = [ln for ln in report.splitlines() if ln.startswith(start)]
    assert len(found) == 1
    return found[0]


def _figures(bt) -> str:
    return (f"Sharpe: {bt.annual_sharpe:.3f}, Annualized return (252 bars/yr): "
            f"{bt.annual_return:.2%}, MaxDD: {bt.max_drawdown:.2%}")


def test_the_no_cost_line_is_the_free_backtest_and_the_with_cost_line_the_costed_one(
        monkeypatch, frame):
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "pinned"))
    free = walk_forward_backtest(frame, window=30, k=0.2, fee_pct=0, slippage_pct=0)
    costed = walk_forward_backtest(frame, window=30, k=0.2, fee_pct=0.3, slippage_pct=0.5)

    out = run_phase0_report(window=30, k=0.2)

    no_cost, with_cost = _line(out, "No cost"), _line(out, "With cost")
    assert no_cost == "No cost  — " + _figures(free)
    assert with_cost == "With cost — " + _figures(costed)
    assert no_cost == ("No cost  — Sharpe: 0.838, Annualized return (252 bars/yr): 15.06%, "
                       "MaxDD: -19.61%")
    assert with_cost == ("With cost — Sharpe: 0.296, Annualized return (252 bars/yr): 3.93%, "
                         "MaxDD: -26.75%")
    # docs/05's acceptance check: the cost model lowers Sharpe against the no-cost run
    assert free.annual_sharpe > costed.annual_sharpe


def test_the_sparse_cell_heading_precedes_its_bullets(monkeypatch, frame):
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "pinned"))
    costed = walk_forward_backtest(frame, window=30, k=0.2, fee_pct=0.3, slippage_pct=0.5)
    assert costed.sparse_warnings                                   # the premise

    lines = run_phase0_report(window=30, k=0.2).splitlines()

    at = lines.index("Sparse cell warnings:")
    bullets = [f"  - {w}" for w in costed.sparse_warnings[:10]]
    assert lines[at + 1:at + 1 + len(bullets)] == bullets


@pytest.mark.parametrize("fee_pct, slippage_pct", [(0, 0), (0.3, 0.5)])
def test_the_backtest_annualises_on_252_bars(frame, fee_pct, slippage_pct):
    bt = walk_forward_backtest(frame, window=30, k=0.2,
                               fee_pct=fee_pct, slippage_pct=slippage_pct)
    n = len(bt.returns)
    assert n > 252                                                  # the premise: 252 != n

    assert bt.annual_return == pytest.approx(bt.equity_curve.iloc[-1] ** (252 / n) - 1)
    mean = float(np.mean(bt.returns.to_numpy()))
    std = float(np.std(bt.returns.to_numpy(), ddof=1))
    assert bt.annual_sharpe == pytest.approx(mean / std * math.sqrt(252))
    # and the equity curve is the compounded strategy returns
    assert bt.equity_curve.iloc[-1] == pytest.approx(float(np.prod(1 + bt.returns.to_numpy())))
