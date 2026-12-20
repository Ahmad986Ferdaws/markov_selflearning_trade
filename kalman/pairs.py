"""Pair qualification — TRAINING-DATA-ONLY diagnostics, never proof.

A Kalman filter does not create cointegration and cannot conjure mean
reversion; it only tracks a relationship that must already exist. These
checks describe the training window and are reported as diagnostics. Passing
them is not evidence of future profitability, and when many pairs are
screened the caller must apply multiple-testing discipline (report the count
screened; the CLI prints it).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from statsmodels.tools.sm_exceptions import CollinearityWarning
from statsmodels.tsa.stattools import adfuller, coint

from .data import PairData


@dataclass
class PairDiagnostics:
    n_train: int
    ols_beta: float
    ols_alpha: float
    eg_pvalue: float            # PROPER Engle-Granger p (statsmodels.coint —
                                # MacKinnon cointegration null, estimated-beta aware)
    resid_adf_stat: float       # naive ADF on the OLS residual, for reference —
                                # anti-conservative (its null ignores that beta
                                # was fitted to minimize this very residual)
    resid_adf_pvalue: float
    half_life_days: float       # residual AR(1) half-life
    resid_autocorr_1: float
    beta_sign_stable: bool      # sign agreement across two half-window OLS fits
    beta_split_drift: float     # |beta_first_half - beta_second_half|
    overlap_ok: bool
    verdict: str                # descriptive only

    def summary(self) -> str:
        return (
            f"n={self.n_train}  beta={self.ols_beta:.3f}  "
            f"EG p={self.eg_pvalue:.3f} (resid-ADF p={self.resid_adf_pvalue:.3f}, "
            f"anti-conservative)  half-life={self.half_life_days:.1f}d  "
            f"rho1={self.resid_autocorr_1:.2f}  sign-stable={self.beta_sign_stable}  "
            f"split-drift={self.beta_split_drift:.3f}\n  -> {self.verdict}"
        )


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    A = np.column_stack([x, np.ones(len(x))])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(coef[0]), float(coef[1]), y - A @ coef


def qualify_pair(pair: PairData, train_end: int, use_log: bool = True,
                 min_overlap: int = 500, train_start: int = 0) -> PairDiagnostics:
    """Diagnostics computed strictly on bars [train_start, train_end)."""
    # A negative bound would silently count from the END of the series (Python
    # slicing) -- lookahead in a training-only diagnostic -- and an over-long
    # one would silently truncate; both are rejected before any bar is read.
    for name, value in (("train_start", train_start), ("train_end", train_end)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                or value < 0):
            raise ValueError(f"qualify_pair: {name} must be a non-negative int, got {value!r}")
    n_bars = len(pair)
    if not train_start < train_end:
        raise ValueError(f"qualify_pair: empty training window "
                         f"[{train_start}, {train_end}); need train_start < train_end")
    if train_end > n_bars:
        raise ValueError(f"qualify_pair: train_end={train_end} exceeds the {n_bars}-bar pair")
    c1 = pair.p1["Close"].to_numpy(float)[train_start:train_end]
    c2 = pair.p2["Close"].to_numpy(float)[train_start:train_end]
    mask = np.isfinite(c1) & np.isfinite(c2)
    c1, c2 = c1[mask], c2[mask]
    if len(c1) < 4:   # the smallest sample statsmodels' coint/adfuller accept
        raise ValueError(f"qualify_pair: only {len(c1)} finite training bars; need at least 4")
    if np.ptp(c2) == 0:
        raise ValueError("qualify_pair: hedge leg is constant over the training window; "
                         "the OLS hedge ratio is undefined")
    if np.ptp(c1) == 0:
        raise ValueError("qualify_pair: first leg is constant over the training window; "
                         "there is no relationship to test")
    if use_log:
        c1, c2 = np.log(c1), np.log(c2)
    n = len(c1)

    beta, alpha, resid = _ols(c1, c2)
    # PROPER Engle-Granger: coint() uses the cointegration null distribution,
    # which accounts for beta being estimated. A raw ADF on the fitted residual
    # is anti-conservative (kept only as a reference number).
    # When the legs are (almost) perfectly collinear coint() warns and returns
    # p=0.0 -- the best possible p-value for a test that could not be run. The
    # warning becomes a verdict note; every other warning is passed through.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, eg_p, _ = coint(c1, c2)
    collinear = False
    for w in caught:
        if issubclass(w.category, CollinearityWarning):
            collinear = True
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno,
                                   source=w.source)
    adf_stat, adf_p, *_ = adfuller(resid, autolag="AIC", result_object=False)

    # AR(1) half-life of the residual
    r_lag, r_now = resid[:-1], resid[1:]
    phi = float(np.dot(r_lag - r_lag.mean(), r_now - r_now.mean())
                / max(np.dot(r_lag - r_lag.mean(), r_lag - r_lag.mean()), 1e-12))
    half_life = float(np.log(0.5) / np.log(abs(phi))) if 0 < abs(phi) < 1 else float("inf")

    rho1 = phi
    b1, _, _ = _ols(c1[: n // 2], c2[: n // 2])
    b2, _, _ = _ols(c1[n // 2:], c2[n // 2:])
    # same non-zero sign in both halves
    sign_stable = bool(np.sign(b1) == np.sign(b2) and np.sign(b2) != 0)
    drift = abs(b1 - b2)

    notes = []
    if n < min_overlap:
        notes.append(f"only {n} training bars, fewer than the {min_overlap} required")
    if collinear:
        notes.append("legs are (almost) perfectly collinear: "
                     "the Engle-Granger p-value is not reliable")
    if eg_p > 0.05:
        notes.append(f"Engle-Granger p={eg_p:.2f}: no cointegration evidence at 5%")
    if not np.isfinite(half_life) or half_life > n / 4:
        notes.append("half-life long relative to window")
    if not sign_stable:
        notes.append("hedge-ratio SIGN flipped between halves")
    verdict = "; ".join(notes) if notes else "diagnostics unremarkable (NOT proof of edge)"
    return PairDiagnostics(n, beta, alpha, float(eg_p),
                           float(adf_stat), float(adf_p),
                           half_life, rho1, bool(sign_stable), drift,
                           n >= min_overlap, verdict)
