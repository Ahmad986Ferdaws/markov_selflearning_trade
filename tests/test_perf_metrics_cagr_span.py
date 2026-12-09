"""perf_metrics annualizes CAGR over the n-1 return intervals, not n marks.

eq[0] is the bar-0 close mark; n equity marks span n-1 bar-to-bar returns,
which is what total_return, vol and Sharpe already use. The CAGR exponent
used n / bars_per_year, so one exact year of returns was annualized as a
year and a bar (and three marks at two bars per year as 1.5 years).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.research import perf_metrics


def _ledger(equity) -> pd.DataFrame:
    """The columns perf_metrics reads, built the way run_ledger builds them."""
    eq = pd.Series(np.asarray(equity, dtype=float))
    n = len(eq)
    return pd.DataFrame({
        "equity": eq,
        "ret": eq.pct_change().fillna(0.0),
        "gross": np.zeros(n),
        "turnover": np.zeros(n),
        "costs": np.zeros(n),
    })


def test_one_exact_year_of_returns_annualizes_to_its_total_return():
    eq = 100.0 * 1.001 ** np.arange(253)          # 253 marks = 252 returns
    m = perf_metrics(_ledger(eq), bars_per_year=252)
    assert m["cagr"] == pytest.approx(1.001 ** 252 - 1, rel=1e-12)
    assert m["cagr"] == pytest.approx(0.286434, abs=1e-6)
    assert m["cagr"] == pytest.approx(m["total_return"], rel=1e-12)


def test_three_marks_at_two_bars_per_year_span_exactly_one_year():
    m = perf_metrics(_ledger([100.0, 110.0, 121.0]), bars_per_year=2)
    assert m["cagr"] == pytest.approx(0.21)
