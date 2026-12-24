"""perf_metrics' turnover, costs, average gross, peak drawdown and Calmar sign.

Five single-line changes to these lines survived every test: summing turnover
or costs replaced by a mean / max, average gross replaced by the maximum
('avg_gross' appeared in no test), the drawdown measured against the first bar
instead of the running peak, and Calmar divided by the signed drawdown (which
prints a POSITIVE Calmar for a losing curve). One hand-built ledger pins them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.research import perf_metrics


def _ledger() -> pd.DataFrame:
    equity = pd.Series([100.0, 120.0, 90.0, 108.0, 99.0])
    return pd.DataFrame({
        "equity": equity,
        "ret": equity.pct_change().fillna(0.0),
        "gross": [0.0, 50.0, 50.0, 0.0, 10.0],
        "turnover": [0.0, 50.0, 0.0, 50.0, 10.0],
        "costs": [0.0, 0.5, 0.1, 0.5, 0.1],
    })


@pytest.fixture(scope="module")
def metrics() -> dict:
    return perf_metrics(_ledger())


def test_turnover_is_the_sum_over_all_bars(metrics):
    assert metrics["turnover"] == 110.0


def test_total_costs_is_the_sum_over_all_bars(metrics):
    assert metrics["total_costs"] == pytest.approx(1.2)


def test_average_gross_is_the_mean_over_all_bars_including_flat_ones(metrics):
    assert metrics["avg_gross"] == 22.0


def test_max_drawdown_is_measured_against_the_running_peak(metrics):
    # 90 against the peak of 120, not -0.10 against the first bar's 100
    assert metrics["max_drawdown"] == -0.25


def test_trades_counts_the_two_flat_to_invested_transitions(metrics):
    assert metrics["trades"] == 2


def test_cagr_annualises_the_four_return_intervals(metrics):
    assert metrics["n"] == 5
    assert metrics["total_return"] == pytest.approx(-0.01)
    assert metrics["cagr"] == pytest.approx(0.99 ** (252 / 4) - 1)
    assert metrics["cagr"] == pytest.approx(-0.469094, abs=1e-6)


def test_calmar_of_a_losing_curve_is_negative(metrics):
    assert metrics["calmar"] < 0
    assert metrics["calmar"] == pytest.approx(metrics["cagr"] / 0.25)
    assert metrics["calmar"] == pytest.approx(-1.876378, abs=1e-6)
    assert np.isfinite(metrics["calmar"])
