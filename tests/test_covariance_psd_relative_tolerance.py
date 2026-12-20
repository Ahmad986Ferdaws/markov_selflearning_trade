"""The covariance PSD guard must scale with the matrix it is checking.

kalman.core._symmetrize tolerated a negative eigenvalue down to
-1e-9 * max(1.0, largest eigenvalue): an ABSOLUTE 1e-9 for every covariance
below 1. The log-price filter runs far below that (q_beta 1e-5, q_alpha 1e-6,
r 1e-5), where a 90%-negative eigenvalue was accepted and silently clipped to
zero. The tolerance is now 1e-9 relative to the largest |eigenvalue| at every
scale; floating-point residue is still clipped, not rejected.
"""

from __future__ import annotations

import numpy as np
import pytest

from kalman.core import PairFilter

LOST_PSD = "covariance lost positive semidefiniteness"


def _filter(p0_diag: tuple[float, float]) -> PairFilter:
    return PairFilter(1e-5, 1e-6, 1e-5, P0=np.diag(p0_diag))


def test_a_large_negative_eigenvalue_is_rejected_at_log_price_scale():
    with pytest.raises(ValueError, match=LOST_PSD):
        _filter((1e-9, -9e-10))


def test_float_residue_is_still_clipped_at_log_price_scale():
    f = _filter((1e-9, -5e-19))                  # 5e-10 of the largest eigenvalue
    assert np.linalg.eigvalsh(f.P).min() == 0.0
    assert f.P == pytest.approx(np.diag([1e-9, 0.0]), rel=1e-12, abs=0.0)


def test_a_negative_eigenvalue_past_the_tolerance_is_still_rejected_at_unit_scale():
    with pytest.raises(ValueError, match=LOST_PSD):
        _filter((1.0, -2e-9))


def test_float_residue_is_still_clipped_at_unit_scale():
    f = _filter((1.0, -5e-10))
    assert np.linalg.eigvalsh(f.P).min() == 0.0
    assert f.P == pytest.approx(np.diag([1.0, 0.0]), rel=1e-12, abs=0.0)


def test_the_tolerance_is_relative_above_one_as_before():
    with pytest.raises(ValueError, match=LOST_PSD):
        _filter((100.0, -2e-7))
    assert np.linalg.eigvalsh(_filter((100.0, -5e-8)).P).min() == 0.0


def test_an_all_zero_covariance_is_accepted_unchanged():
    assert np.array_equal(_filter((0.0, 0.0)).P, np.zeros((2, 2)))
