# 20 — Kalman pairs-trading research framework (`kalman/`)

A rigorous, reproducible Kalman-filter research harness for dynamic pairs trading, with a
local-linear-trend filter as a separate secondary module. **Simulation and paper research
only** — no profitability claim, no broker integration, no live orders. Built to the same
standard as the rest of this repo: causal by construction, costs on real two-leg notional,
honest walk-forward, and a report that says "no edge" when that is the finding.

## Model

Dynamic hedge ratio (pairs): state `x_t = [beta_t, alpha_t]'`, random walk `F = I`:

```
x_t = x_{t-1} + w_t,          w_t ~ N(0, diag(q_beta, q_alpha))
y_t = [p2_t, 1] x_t + v_t,    v_t ~ N(0, R),      y_t = p1_t
```

Retained per bar (`StepRecord`): prior state/covariance, innovation `e_t`, innovation
variance `S_t`, standardized innovation `z_t = e_t/sqrt(S_t)`, Kalman gain, posterior
state/covariance, state intervals, predictive log-likelihood, NIS. **The trading signal is
the pre-update innovation** — the posterior (which has seen `y_t`) never forms the same
bar's signal.

Trend filter (secondary): `x = [level, velocity]`, `F = [[1, dt], [0, 1]]`, `H = [1, 0]`,
with the integrated continuous-time `Q(dt)` so irregular intervals scale correctly.
Velocity crossings are a *feature to test against MA baselines*, not an assumed edge.

## Numerical contract

Joseph-form update + symmetrization + PSD guard; no matrix inversion in the recursion
(scalar `S`; only the OLS prior inverts a 2×2 `X'X` once);
`S_t > 0` verified every step; non-finite inputs raise; missing observations are explicit
predict-only steps; `q_beta` and `q_alpha` are separate (different units — `Q = qI` is not
assumed). Init modes: diffuse or training-only OLS; both pair with a no-trade warm-up.

Adaptive Q: `Q_t = Q_base * clip((sigma_{t-1}/sigma_ref)^gamma, m_min, m_max)` — realized
vol strictly lagged, reference from training data only, clipped, never backfilled.

## Timing convention (enforced structurally + by test)

```
observation(t) close  ->  signal(t) from PRE-update innovation  ->  order(t)
                      ->  execution at open(t+1)                 [same-close prohibited]
```

The ledger consumes `decisions[t-1]` at bar `t`'s open — bar-t information cannot touch
bar-t holdings even if the strategy layer misbehaves.

## Accounting (the only P&L source)

Explicit two-leg cash-and-holdings ledger: shares of both legs, marked at closes, filled at
next open. Costs on actually traded notional: commission + half-spread + slippage per side,
short borrow per bar, financing on negative cash. Hedge modes: FREEZE (beta fixed for the
trade) or REHEDGE (re-target beyond a threshold) — both charge full turnover. The shortcut
`position * posterior_spread.diff() / spread_std` is banned and structurally absent (tested):
a drifting posterior beta re-prices the past and books unobtainable P&L.

Price representations: LOG (default; beta = elasticity → dollar exposures, gross normalized
to `|L1| + |L2| = gross_target`, then shares) or LEVEL (beta = share ratio → shares). Never
mixed.

## Strategy & safety

Hysteretic state machine (`exit_z < entry_z` validated), emergency stop, max holding,
cooldown, warm-up; gates for warm-up, stale data, invalid signal, extreme beta, and relationship
health. Health monitoring is unit-aware and causal, never the raw covariance trace (mixed
units, price-scale dependent). The walk-forward's gate is `health_from_signal`: a trailing
mean z² window plus a lagged |z| CUSUM, identical for every variant. `health_series` is the
record-based form for Kalman output (an NIS window in place of z², the same CUSUM, plus a
beta-uncertainty ratio); the walk-forward does not use it.

## Walk-forward protocol

Chronological folds: **train** (qualification + likelihood calibration on positive-parameter
grids) → **validation** (choose entry/exit from a small predeclared set) → **test** (once,
untouched) → roll. Variants compared under identical data, execution, and costs — a variant
can differ only in how it produces `(z_t, beta_t)`:
static OLS · rolling OLS · EW recursive regression · fixed-Q Kalman · adaptive-Q Kalman ·
cash. Metrics are frequency-aware (CAGR, vol, Sharpe/Sortino/Calmar, maxDD, turnover,
costs, trades); a moving-block bootstrap Sharpe CI is provided. Kalman optimality is
conditional on correct specification and **does not establish a trading edge**.

## Defaults (all configurable)

SPY/QQQ daily from this repo's pinned 20-year snapshots (offline, reproducible) · $100k
capital · gross target $100k, cap 2× · entry z 2.0 / exit 0.5 / stop 4.0 · warm-up 60 ·
commission 1bp + half-spread 2bp + slippage 2bp per side · borrow 25bp/yr · next-open fills.

The walk-forward uses folds of train 1000 / validation 250 / test 250 bars with an expanding
training window, rolled by the test length (hence 15 folds on the 5,029 shared SPY/QQQ bars).
Strategy: max holding 60 bars, cooldown 5 bars after any exit, extreme-beta breaker outside
[-5, 5]. Ledger: FREEZE hedge mode (rehedge threshold 0.10 when REHEDGE is chosen), financing
0 bp. Baseline windows: trailing z-score 60 bars for the three OLS variants, rolling OLS 120
bars, EW forgetting factor 0.99. Health gate: 40-bar mean z² limit 2.5, CUSUM k 0.5 / h 15.
Adaptive Q: 20-bar lagged vol, gamma 1, multiplier clipped to [0.25, 4]. Calibration grids:
q_beta in {1e-7, 1e-6, 1e-5, 1e-4}, r in {1e-5, 1e-4, 1e-3, 1e-2}, q_alpha = 0.1 × q_beta.
Sharpe CI: 500 resamples, 20-bar blocks, seed 0.

Entry z 2.0 / exit 0.5 are `StrategyConfig`'s defaults. The walk-forward does not trade them
as given: it chooses (entry, exit) per fold and variant on the validation window from the
predeclared grid (1.5, 0.5), (2.0, 0.5), (2.5, 1.0).

## Findings (honest)

- **Qualification says no:** SPY/QQQ proper Engle–Granger p ≈ 0.43 on the train half
  (0.83 on fold 0) — the first release mislabeled a raw residual-ADF p ≈ 0.21 as "EG";
  the corrected statistic is *weaker* still. Residual half-life ≈ 194
  days — *no stationarity evidence at 5%*. The diagnostics correctly warn this classic
  "obvious" pair is a poor cointegration candidate before a single trade.
- The exact-specification test shows ~95% coverage of the filter's own uncertainty — the
  implementation is correct; any lack of edge is the strategy's problem, not the filter's.
- **Corrected walk-forward (post-review, 2026-09):** 15 folds / 20 years, all six variants
  under the now-truly-identical engine (β-weighted LOG sizing, symmetric signal-health
  gate, no per-fold warm-up re-blanking, predictive-likelihood calibration):

  | variant | mean test Sharpe | 90% CI (block bootstrap) | total test ret | trades | gated | z-std | costs ($) |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | static_ols | −0.01 | [−0.18, 0.57] | +3.1% | 75 | 1100 | 1.32 | 7,812 |
  | rolling_ols | −0.77 | [−1.17, −0.42] | −18.8% | 64 | 1013 | 1.37 | 6,644 |
  | ew_ols | −0.30 | [−0.56, 0.19] | −4.7% | 61 | 1028 | 1.38 | 6,434 |
  | kalman_fixed | −0.08 | [−0.33, 0.35] | +0.3% | 23 | 47 | 0.55 | 2,339 |
  | kalman_adaptive | −0.27 | [−0.63, 0.15] | −5.6% | 37 | 27 | 0.61 | 3,704 |
  | cash | 0.00 | — | 0.0% | 0 | 0 | — | 0 |

  *gated* is the number of health-gated test bars, out of 3,750 (15 folds × 250 bars).

  The two Sharpe columns are different statistics: *mean test Sharpe* is the average of the
  15 per-fold Sharpes; the CI is a block bootstrap of the Sharpe of the pooled test returns
  (all folds concatenated), so it is not centred on the first column.

  The health gate is the same rule for every variant but does not bite equally: it held the
  three OLS baselines flat on 27–29% of test bars and the Kalman variants on about 1%,
  because the rule is on z² and the baselines' z runs at std ~1.3 against ~0.55–0.61.
  kalman_fixed placed no trade in 7 of the 15 test folds and kalman_adaptive in 5; each such
  fold counts as Sharpe 0.00 in the mean, so −0.08 averages 8 traded folds with 7 zeros.
  The likelihood calibration chose r = 1e-05, the smallest value on its grid, in all 15
  folds, so the optimum may lie below the grid.

  Every CI straddles or sits below zero: **no robust edge after costs**, now with interval
  evidence rather than a bare point estimate. The z-std column discloses that the Kalman
  innovations run at ~0.55 realized std (its S_t over-estimates), so its fixed z-thresholds
  trade ~3× less often than the baselines' — a scale caveat the report prints rather than
  hides. The verdict is unchanged from the first release, but it is now earned under the
  corrected methodology instead of inherited from an asymmetric one.

## Mandatory-test mapping (16/16)

| # | Criterion | Test |
|---|---|---|
| 1 | Known drifting-beta recovery in bounds | `test_recovers_known_drifting_beta` (incl. 2-sd coverage) |
| 2 | Constant-state convergence | `test_constant_state_converges_and_stays` |
| 3 | Batch == one-at-a-time replay | `test_batch_equals_replay`, `kalman-cli replay` (exits 1 on disagreement) |
| 4 | Future data cannot change the past | `test_future_data_cannot_change_past` |
| 5 | Signal-to-execution lag | `test_one_bar_execution_lag` |
| 6 | Covariance symmetric PSD | `test_covariance_symmetric_psd` |
| 7 | `S_t > 0` | `test_innovation_variance_positive` |
| 8 | Hand-reconciled two-leg P&L/turnover/costs | `test_hand_reconciled_two_leg_pnl`, `test_hedge_modes_differ_and_both_pay` |
| 9 | Cost monotonicity | `test_cost_monotonicity` |
| 10 | Bad data rejected | `test_bad_data_rejected`, `test_missing_observation_explicit` |
| 11 | No backfill / centered windows / future params | `test_no_backfill_or_centered_windows_in_source`, `test_causal_z_uses_only_lagged_history`, `test_warmup_forces_flat` |
| 12 | Adaptive Q lagged + bounded | `test_adaptive_q_lagged_and_bounded` |
| 13 | Identical assumptions across variants | `test_variants_share_execution_engine`, `test_cash_reference_is_flat` |
| 14 | Reproducible randomness | `test_reproducible_synthetic` |
| 15 | Report regenerates | `test_walkforward_report_regenerates_identically` |
| 16 | Passing ≠ profitability | no test asserts positive P&L (grep the suite) |

## Adversarial review round (2026-09-08) — 12 findings, all fixed

A hostile logic review after release found one CRITICAL and several MAJOR defects; every
fix carries a regression test:

1. **CRITICAL — LOG sizing ignored β's magnitude** (only its sign reached the ledger, so
   dynamic-vs-static hedge ratios were never actually compared). Now a true elasticity
   hedge: `|notional₂| = |β|·|notional₁|`, gross-normalized.
2. **Health gate was Kalman-only** — baselines faced four gates, Kalman five. Replaced in
   the walk-forward by `health_from_signal`, an identical z-based causal gate per variant.
3. **Warm-up re-blanked every fold** (first 60 of 250 test bars structurally dead). The
   state machine now counts causal history (`_seen=start`).
4. **Calibration likelihood leaked** (OLS prior fitted on the window it was scored on).
   Now init on the first fifth, scored strictly after.
5. **"EG" p-values were raw residual-ADF** (anti-conservative). Now `statsmodels.coint`,
   with the naive number kept and labeled anti-conservative.
6. Audit-table index misalignment; missed-fill `beta_entry` desync in REHEDGE; trades
   undercounted on retried fills; unreachable cooldown branch + cooldown not ticking on
   gated bars; `tr0` ignored under rolling windows; bootstrap final-block exclusion;
   bare `assert` in the ledger — all fixed.

The verdict did not change; the *evidence quality* did.

## Known limitations (stated, not hidden)

Single-pair portfolio (multi-pair limits not yet aggregated); no dividend/total-return or
corporate-action adjustment beyond yfinance auto-adjust; no market-impact model beyond
linear bps; matplotlib report plots not generated (text report + audit table);
level-model sizing is share-based without a separate residual-dollar translation; deflated
Sharpe not implemented (the block-bootstrap CI now appears in every report); Kalman z-scale
mismatch (z-std ≈ 0.55) is disclosed but not re-calibrated away; the likelihood calibration
chose r = 1e-05, the smallest value on its grid, in all 15 folds, so the optimum may lie
below the grid. None of these affect the
causality or accounting contracts, which are test-enforced.

Fold boundaries: each test fold starts flat with fresh capital, and a position still open on
its last bar is marked at the close, not liquidated, so its exit costs are not charged. This
flatters the net results of any fold that ends invested, slightly.

## Reproduce

```bash
pytest tests/test_kalman_core.py tests/test_kalman_ledger.py tests/test_kalman_research.py -q
kalman-cli demo && kalman-cli replay && kalman-cli trend
kalman-cli pairs                # SPY QQQ (or: kalman-cli pairs GLD TLT)
kalman-cli walkforward          # full report with VERDICT
```
