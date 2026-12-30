"""The walk-forward report's rows line up under the header.

The header right-aligned 'total ret' in 10 columns while the row formatted the
value in 9, so every row was one character short and trades / gated / z-std /
costs sat one column left of their titles. The other cell tests compare
`row.split()`, which cannot see widths. The CI cell was built from the rounded
floats' repr and printed '[-0.0,0.6]'; it now prints two decimals, no '-0.00'.

Hand-built aggregate, no walk-forward run.
"""

from __future__ import annotations

import pytest

from kalman.research import format_report


@pytest.fixture(scope="module")
def table() -> dict[str, str]:
    kalman = {"folds": 5, "mean_test_sharpe": 0.16, "sharpe_ci90": (-0.0, 0.6),
              "total_test_return": 0.031, "trades": 75, "gated_bars": 1100,
              "mean_z_std": 1.32, "total_costs": 7812.0, "flat_folds": 0}
    cash = {"folds": 5, "mean_test_sharpe": 0.0, "sharpe_ci90": (None, None),
            "total_test_return": 0.0, "trades": 0, "gated_bars": 0,
            "mean_z_std": None, "total_costs": 0.0, "flat_folds": 0}
    res = {"folds": [{"diagnostics": "d", "calibrated": {}}],
           "aggregate": {"kalman_fixed": kalman, "cash": cash}}
    lines = format_report(res, "SYN").splitlines()
    (header,) = [ln for ln in lines if ln.startswith("variant")]
    (kalman_row,) = [ln for ln in lines if ln.startswith("kalman_fixed")]
    (cash_row,) = [ln for ln in lines if ln.startswith("cash")]
    return {"header": header, "kalman_fixed": kalman_row, "cash": cash_row}


def _right_edge(line: str, text: str) -> int:
    assert line.count(text) == 1
    return line.index(text) + len(text)


def test_the_header_and_every_row_are_the_same_width(table):
    assert len(table["header"]) == 93
    assert len(table["kalman_fixed"]) == 93
    assert len(table["cash"]) == 93


@pytest.mark.parametrize("title, cell", [
    ("total ret", "3.1%"),
    ("trades", "75"),
    ("gated", "1100"),
    ("z-std", "1.32"),
    ("costs", "7812"),
    ("CI90", "[0.00,0.60]"),
])
def test_each_cell_ends_under_the_end_of_its_title(table, title, cell):
    assert _right_edge(table["kalman_fixed"], cell) == _right_edge(table["header"], title)


def test_the_interval_prints_two_decimals_and_no_negative_zero(table):
    assert table["kalman_fixed"].split()[3] == "[0.00,0.60]"


def test_a_missing_interval_still_prints_na(table):
    assert table["cash"].split()[3] == "n/a"
