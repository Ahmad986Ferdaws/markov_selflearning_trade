"""format_report says so when a baseline beats the bar the verdict uses.

The VERDICT is built from kalman_fixed and kalman_adaptive only, yet its "no
robust edge after costs in this walk-forward" sentence reads as a statement
about the whole run. A baseline (static_ols, rolling_ols, ew_ols) whose mean
test Sharpe is strictly above the same bar, max(0.5, cash Sharpe), now gets a
'NOTE: baseline ...' line above the verdict. Both verdict sentences and the
verdict's place as the last line are unchanged.

Hand-built result dicts, no walk-forward runs.
"""

from __future__ import annotations

from kalman.research import format_report

NO_EDGE = "VERDICT: no robust edge after costs"
POSITIVE = "VERDICT: test Sharpe is positive"


def _row(sharpe: float) -> dict:
    return {"folds": 1, "mean_test_sharpe": sharpe, "sharpe_ci90": (None, None),
            "total_test_return": 0.0, "total_costs": 0.0, "trades": 0,
            "gated_bars": 0, "mean_z_std": None, "flat_folds": 0}


def _report(**sharpes: float) -> str:
    base = {"static_ols": 0.0, "rolling_ols": 0.0, "ew_ols": 0.0,
            "kalman_fixed": -0.2, "kalman_adaptive": 0.1, "cash": 0.0}
    base.update(sharpes)
    res = {"folds": [{"diagnostics": "d", "calibrated": {}}],
           "aggregate": {variant: _row(sharpe) for variant, sharpe in base.items()}}
    return format_report(res, "SYN")


def _baseline_notes(report: str) -> list[str]:
    return [ln for ln in report.splitlines() if ln.startswith("NOTE: baseline")]


def test_a_baseline_above_the_bar_is_named_above_an_unchanged_verdict():
    lines = _report(static_ols=2.4, rolling_ols=0.5, ew_ols=0.1).splitlines()
    notes = [ln for ln in lines if ln.startswith("NOTE: baseline")]
    assert notes == ["NOTE: baseline static_ols has mean test Sharpe 2.40, above the 0.50 bar; "
                     "the verdict below judges the Kalman variants only."]
    assert lines[-1].startswith(NO_EDGE)
    assert lines[-2] == ""
    assert lines[-3] == notes[0]


def test_a_baseline_exactly_at_the_bar_gets_no_note():
    assert _baseline_notes(_report(rolling_ols=0.5)) == []


def test_a_cash_sharpe_above_one_half_raises_the_bar():
    assert _baseline_notes(_report(static_ols=0.8, cash=1.0)) == []
    notes = _baseline_notes(_report(static_ols=1.2, cash=1.0))
    assert len(notes) == 1
    assert notes[0].startswith("NOTE: baseline static_ols has mean test Sharpe 1.20, above the 1.00 bar;")


def test_a_nan_baseline_sharpe_gets_no_note():
    assert _baseline_notes(_report(static_ols=float("nan"))) == []


def test_the_note_is_still_printed_next_to_the_positive_verdict():
    lines = _report(static_ols=2.4, kalman_fixed=3.0).splitlines()
    assert len([ln for ln in lines if ln.startswith("NOTE: baseline")]) == 1
    assert lines[-1].startswith(POSITIVE)


def test_the_kalman_variants_and_cash_never_get_a_baseline_note():
    report = _report(kalman_fixed=9.0, kalman_adaptive=9.0, cash=5.0)
    assert _baseline_notes(report) == []
    assert _baseline_notes(_report(kalman_fixed=9.0, kalman_adaptive=9.0)) == []
    assert _baseline_notes(_report(cash=float("nan"), kalman_fixed=float("nan"))) == []


def test_every_baseline_above_the_bar_is_named_in_table_order():
    notes = _baseline_notes(_report(static_ols=0.9, rolling_ols=0.2, ew_ols=1.5))
    assert [n.split()[2] for n in notes] == ["static_ols", "ew_ols"]
