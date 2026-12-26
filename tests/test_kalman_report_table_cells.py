"""Pins for the walk-forward report's header block and table cells.

format_report prints the diagnostics and calibration of fold 0 only, and a
variant whose bootstrap interval is missing gets 'n/a' in the CI90 cell.
Both survived mutation: every existing hand-built report has one fold, so
printing two went unnoticed, and only the z-std 'n/a' was pinned (by
tests/test_kalman_zero_zstd.py), so '[None,None]' in the CI cell passed.

Assertions are on named rows, never on the total line count: other caveat
lines may be appended after the table.
"""

from __future__ import annotations

import pytest

from kalman.research import format_report

COLUMNS = ["variant", "folds", "test Sharpe", "CI90", "total ret", "trades", "gated",
           "z-std", "costs"]


def _row(**over) -> dict:
    return {"folds": 2, "mean_test_sharpe": 0.0, "sharpe_ci90": (None, None),
            "total_test_return": 0.0, "total_costs": 0.0, "trades": 0,
            "gated_bars": 0, "mean_z_std": None, **over}


@pytest.fixture(scope="module")
def lines() -> list[str]:
    res = {"folds": [{"diagnostics": "DIAG-ZERO", "calibrated": {"r": 1}},
                     {"diagnostics": "DIAG-ONE", "calibrated": {"r": 2}}],
           "aggregate": {"kalman_fixed": _row(mean_test_sharpe=0.1),
                         "cash": _row(sharpe_ci90=(-0.25, 0.5))}}
    return format_report(res, "SYN").splitlines()


def _starting(lines: list[str], prefix: str) -> list[str]:
    return [ln for ln in lines if ln.startswith(prefix)]


def test_the_header_counts_every_fold(lines):
    assert lines[0] == "=== Kalman pairs walk-forward: SYN ==="
    assert lines[1].startswith("folds: 2 ")


def test_only_fold_0_is_printed(lines):
    report = "\n".join(lines)
    assert "DIAG-ZERO" in report
    assert "DIAG-ONE" not in report
    assert len(_starting(lines, "fold 0 diagnostics")) == 1
    assert len(_starting(lines, "fold 0 calibration")) == 1
    assert _starting(lines, "fold 1") == []


def test_a_missing_interval_prints_na_in_the_ci_cell(lines):
    (row,) = _starting(lines, "kalman_fixed")
    #                      variant         folds sharpe  CI90   ret    trades gated z-std costs
    assert row.split() == ["kalman_fixed", "2", "0.10", "n/a", "0.0%", "0", "0", "n/a", "0"]


def test_a_real_interval_prints_both_ends_in_brackets(lines):
    (row,) = _starting(lines, "cash")
    assert row.split() == ["cash", "2", "0.00", "[-0.25,0.50]", "0.0%", "0", "0", "n/a", "0"]


def test_the_table_header_names_the_nine_columns_in_order(lines):
    (header,) = _starting(lines, "variant")
    positions = [header.index(name) for name in COLUMNS]
    assert positions == sorted(positions)
    # nothing else is on the header line
    assert header.split() == " ".join(COLUMNS).split()
    # the rows follow the header directly, in aggregate order
    at = lines.index(header)
    assert lines[at + 1].startswith("kalman_fixed") and lines[at + 2].startswith("cash")
