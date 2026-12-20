"""format_daily_report states the basis of its Sharpe column.

app/services/evaluation.py annualises every policy's Sharpe with sqrt(252),
also for a crypto symbol that has a bar on all 7 weekdays, and the column was
labelled only "Sharpe". The report now carries one line under the policy rows
naming the basis. The line sits before WARNINGS, which must stay last.

Offline and deterministic: hand-built report objects, no data.
"""

from __future__ import annotations

import pytest

from app.services.evaluation import (
    ANN,
    AccuracyMetrics,
    DailyReport,
    PolicyResult,
    format_daily_report,
)

BASIS_LINE = "  (Sharpe is annualised at 252 bars a year for every symbol, including 7-day crypto)"


def _report(warnings: list[str]) -> DailyReport:
    accuracy = AccuracyMetrics(
        hit_rate=0.9, balanced_accuracy=0.8, log_loss=0.3, naive_hit_rate=0.7,
        naive_balanced=0.5, naive_log_loss=0.9, persistence_hit_rate=0.9,
        persistence_balanced=0.8, n=40, n_switch=4, switch_recall=0.0, switch_attempts=0)
    return DailyReport(
        symbol="BTC-USD", chosen_window=20, chosen_k=0.5, train_size=100, test_size=40,
        regime_mix={"sideways": 0.6, "bull": 0.4}, accuracy=accuracy,
        policies=[PolicyResult("baseline", -0.1, -0.5, -0.2, 3, 0.02),
                  PolicyResult("buy_hold", -0.2, -0.4, -0.3, 1, 0.008)],
        train_best_score=0.85, data_hash="abcdef0123456789", warnings=warnings,
    )


def test_the_stated_basis_is_the_one_the_engine_uses():
    assert ANN == pytest.approx(252 ** 0.5)


def test_the_report_names_the_sharpe_basis_right_after_the_last_policy_row():
    lines = format_daily_report(_report([])).splitlines()

    assert "252 bars a year" in "\n".join(lines)
    assert lines.count(BASIS_LINE) == 1
    assert lines[lines.index(BASIS_LINE) - 1].startswith("  buy_hold")
    assert lines[-1] == BASIS_LINE


def test_the_basis_line_comes_before_the_warnings_which_stay_last():
    out = format_daily_report(_report(["gate fired"]))
    lines = out.splitlines()

    assert lines.index(BASIS_LINE) < lines.index("WARNINGS:")
    assert out.endswith("WARNINGS:\n  - gate fired")
