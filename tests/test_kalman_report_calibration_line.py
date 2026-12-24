"""The report's fold-0 calibration line prints values with %g, not a dict repr.

q_alpha is tied to q_beta as q_beta * 0.1, so the line used to read
`{'q_beta': 1e-05, 'q_alpha': 1.0000000000000002e-06, 'r': 1e-05}`: a float
residue inside a Python dict repr. Only the printed line changes; the result
dict keeps the full-precision floats.
"""

from __future__ import annotations

from kalman.research import format_report


def _report(calibrated: dict) -> tuple[str, dict]:
    row = {"folds": 1, "mean_test_sharpe": 0.0, "sharpe_ci90": (None, None),
           "total_test_return": 0.0, "total_costs": 0.0, "trades": 0,
           "gated_bars": 0, "mean_z_std": 1.0}
    res = {"folds": [{"diagnostics": "d", "calibrated": calibrated}],
           "aggregate": {"kalman_fixed": row}}
    return format_report(res, "SYN"), res


def _calibration_lines(report: str) -> list[str]:
    return [ln for ln in report.splitlines() if ln.startswith("fold 0 calibration")]


def test_the_calibration_line_is_key_value_pairs_without_float_residue():
    calibrated = {"q_beta": 1e-05, "q_alpha": 1e-05 * 0.1, "r": 1e-05}
    assert repr(calibrated["q_alpha"]) == "1.0000000000000002e-06"     # the residue is real
    report, _ = _report(calibrated)
    assert _calibration_lines(report) == [
        "fold 0 calibration: q_beta=1e-05, q_alpha=1e-06, r=1e-05"]
    assert "0000000002" not in report
    assert "{" not in report


def test_the_result_dict_keeps_the_full_precision_values():
    calibrated = {"q_beta": 1e-05, "q_alpha": 1e-05 * 0.1, "r": 1e-05}
    _, res = _report(calibrated)
    assert res["folds"][0]["calibrated"] == {"q_beta": 1e-05, "q_alpha": 1.0000000000000002e-06,
                                             "r": 1e-05}


def test_an_empty_calibration_prints_the_bare_label():
    report, _ = _report({})
    assert _calibration_lines(report) == ["fold 0 calibration: "]
