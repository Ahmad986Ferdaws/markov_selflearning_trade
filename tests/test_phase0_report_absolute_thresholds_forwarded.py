"""In absolute mode the Phase 0 report's forecast and both backtests use the
thresholds named in its header.

run_phase0_report (app/services/regime.py) forwards `bull_fwd, bear_fwd` to
regime_feature and to the no-cost and with-cost walk_forward_backtest calls.
Dropping the threshold keywords from any of the three left the suite green:
the report would then print a forecast or a Sharpe computed at the default
+/-2% under a header naming the caller's thresholds. Each printed line is
compared here with the same figure computed directly at those thresholds.
load_or_fetch is monkeypatched, so no snapshot is read and nothing is
downloaded. Absolute mode only: zscore with custom thresholds is a different
path (it logs the ignored-threshold warning).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import data_cache
from app.services.regime import (
    STATE_ORDER,
    regime_feature,
    run_phase0_report,
    walk_forward_backtest,
)

KW = dict(window=20, mode="absolute", bull_thresh=0.004, bear_thresh=-0.003)
DEFAULTS = dict(window=20, mode="absolute")            # thresholds left at +/-2%


def _history(rows: int, seed: int = 0) -> pd.DataFrame:
    """A seeded random-walk Close frame with `rows` daily bars."""
    rng = np.random.default_rng(seed)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


def _serve(monkeypatch, frame: pd.DataFrame) -> None:
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))


def _feature_line(feat) -> str:
    return (f"Current regime feature: state={feat.state}, p_next: "
            + ", ".join(f"{s}={feat.p_next[s]:.4f}" for s in STATE_ORDER))


def _backtest_line(label: str, bt) -> str:
    return (f"{label} Sharpe: {bt.annual_sharpe:.3f}, Annualized return (252 bars/yr): "
            f"{bt.annual_return:.2%}, MaxDD: {bt.max_drawdown:.2%}")


def _mix_line(bt) -> str:
    return "Regime mix: " + ", ".join(f"{s}={share:.1%}" for s, share in bt.regime_mix.items())


def test_the_absolute_report_prints_the_forecast_and_backtests_at_its_own_thresholds(monkeypatch):
    frame = _history(400, seed=0)
    feat = regime_feature(frame, **KW)
    no_cost = walk_forward_backtest(frame, fee_pct=0, slippage_pct=0, **KW)
    cost = walk_forward_backtest(frame, fee_pct=0.3, slippage_pct=0.5, **KW)

    # the premise: on this frame every pinned line differs from the one the
    # default +/-2% thresholds would have produced
    default_no_cost = walk_forward_backtest(frame, fee_pct=0, slippage_pct=0, **DEFAULTS)
    default_cost = walk_forward_backtest(frame, fee_pct=0.3, slippage_pct=0.5, **DEFAULTS)
    assert _feature_line(feat) != _feature_line(regime_feature(frame, **DEFAULTS))
    assert _backtest_line("No cost  —", no_cost) != _backtest_line("No cost  —", default_no_cost)
    assert _backtest_line("With cost —", cost) != _backtest_line("With cost —", default_cost)
    assert _mix_line(cost) != _mix_line(default_cost)

    _serve(monkeypatch, frame)
    lines = run_phase0_report(symbol="ABS-USD", **KW).splitlines()

    assert "Labelling: absolute (bull>=0.004, bear<=-0.003)" in lines
    assert _feature_line(feat) in lines
    assert _backtest_line("No cost  —", no_cost) in lines
    assert _backtest_line("With cost —", cost) in lines
    assert _mix_line(cost) in lines
