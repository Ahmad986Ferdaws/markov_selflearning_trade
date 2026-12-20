"""calibrate must score q_alpha = q_beta * q_alpha_frac and keep the first cell on a tie.

The returned q_alpha is tested elsewhere; the q_alpha each grid cell is SCORED
with was not, so scoring every cell with q_alpha = q_beta (and still returning
the tied fraction) went unnoticed: the likelihood surface would then describe
a filter other than the one handed back. The selection is a strict `ll > best`,
so on equal likelihoods the first cell in q_beta-major order wins; `>=` would
return the last. train_loglik is replaced by a recorder with a constant score.
"""

from __future__ import annotations

import numpy as np
import pytest

import kalman.research as research
from kalman.research import calibrate


def test_every_cell_is_scored_with_the_tied_q_alpha_and_a_tie_keeps_the_first(monkeypatch):
    calls: list[tuple[float, float, float]] = []

    def constant_loglik(y, x, q_beta, q_alpha, r, **kwargs):
        calls.append((q_beta, q_alpha, r))
        return -5.0

    monkeypatch.setattr(research, "train_loglik", constant_loglik)
    y = np.linspace(1.0, 2.0, 100)
    qb, qa, r, surface = calibrate(y, y, q_betas=(1e-6, 1e-5), rs=(1e-4, 1e-3),
                                   q_alpha_frac=0.25)

    # q_beta-major order, q_alpha tied to the cell's own q_beta
    assert calls == [(1e-6, 1e-6 * 0.25, 1e-4), (1e-6, 1e-6 * 0.25, 1e-3),
                     (1e-5, 1e-5 * 0.25, 1e-4), (1e-5, 1e-5 * 0.25, 1e-3)]
    # four equal likelihoods: the FIRST cell is returned, not the last
    assert (qb, qa, r) == (1e-6, 0.25e-6, 1e-4)
    assert qa == pytest.approx(2.5e-7)
    assert len(surface) == 4
    assert list(zip(surface["q_beta"], surface["r"], strict=True)) == \
        [(c[0], c[2]) for c in calls]
    assert surface["loglik"].tolist() == [-5.0] * 4
