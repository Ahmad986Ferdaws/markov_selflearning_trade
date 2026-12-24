"""walk_forward_backtest (app/services/regime.py) refuses a combined cost of 100% or more.

regime-cli checks each rate alone, so --fee-pct 60 --slippage-pct 60 passed and
the report printed a drawdown beyond total loss: one turn cost 120% of the
position and equity went negative. evaluate() already refuses the sum; the
Phase 0 backtest now does too. load_or_fetch is monkeypatched, so no snapshot
is read and nothing is downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.cli import regime as cli
from app.config import Settings
from app.services import data_cache
from app.services.regime import walk_forward_backtest

MESSAGE = "combined one-way cost must be below 100 percent"


def _history(rows: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.mark.parametrize("fee_pct, slippage_pct", [(60, 60), (50, 50)])
def test_a_combined_cost_of_100_percent_or_more_is_refused(fee_pct, slippage_pct):
    with pytest.raises(ValueError, match=MESSAGE):
        walk_forward_backtest(_history(), fee_pct=fee_pct, slippage_pct=slippage_pct)


@pytest.mark.parametrize("fee_pct, slippage_pct", [(float("nan"), 0.5), (0.3, float("inf"))])
def test_a_non_finite_rate_is_refused_by_the_per_rate_check(fee_pct, slippage_pct):
    # still refused; since the per-rate check was added it answers first, with
    # evaluate()'s message, before the sum is looked at
    with pytest.raises(ValueError, match="cost percentages must be finite and nonnegative"):
        walk_forward_backtest(_history(), fee_pct=fee_pct, slippage_pct=slippage_pct)


def test_a_combined_cost_just_below_100_percent_still_runs():
    # window=5, k=0.2 so the strategy does turn over and the cost is really charged
    history = _history()
    bt = walk_forward_backtest(history, window=5, k=0.2, fee_pct=49.9, slippage_pct=50)
    free = walk_forward_backtest(history, window=5, k=0.2)
    assert (bt.states == "bull").any()
    assert len(bt.returns) == len(free.returns) > 2
    assert bt.returns.min() < free.returns.min()


def test_regime_cli_refuses_the_combined_cost_before_any_data_is_loaded(monkeypatch, capsys):
    # regime-cli now checks the sum itself (argparse error, exit 2), so the
    # backtest's own refusal is the second line of defence for other callers.
    def _loader(symbol, years=3, **kw):
        raise AssertionError("the loader must not be reached")

    monkeypatch.setattr(data_cache, "load_or_fetch", _loader)
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    with pytest.raises(SystemExit) as exc:
        cli.main(["--fee-pct", "60", "--slippage-pct", "60"])

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "fee and slippage together must be below 100 percent" in captured.err
    assert "Traceback" not in captured.err
