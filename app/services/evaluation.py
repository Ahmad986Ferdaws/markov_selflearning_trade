"""Phase A — daily walk-forward evaluation: regime accuracy + trading comparison.

Everything here is DAILY and CAUSAL. The signal clock equals the trade clock
(one decision per bar), so the comparison actually measures something. No
lookahead: at decision time t we use only returns up to and including t.

Two distinct questions are answered separately (R0):
  1. Prediction accuracy — does the Markov model predict tomorrow's regime?
  2. Trading edge — does acting on it beat buy-and-hold, net of costs?
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from numbers import Real
from typing import TypedDict

import numpy as np
import pandas as pd

from app.services.data_cache import history_hash
from app.services.regime import STATE_ORDER, STATE_TO_IDX, label_state

ANN = math.sqrt(252)
_EPS = 1e-12


# --------------------------------------------------------------------------- #
# Causal states
# --------------------------------------------------------------------------- #
def causal_states(returns: pd.Series, window: int, k: float) -> list[str | None]:
    """Per-day state using only a trailing window (no lookahead). None in warmup."""
    mean = returns.rolling(window=window, min_periods=window).mean()
    std = returns.rolling(window=window, min_periods=window).std()
    return [label_state(m, s, k) for m, s in zip(mean, std)]


# --------------------------------------------------------------------------- #
# Result containers
# --------------------------------------------------------------------------- #
@dataclass
class AccuracyMetrics:
    hit_rate: float
    balanced_accuracy: float
    log_loss: float
    naive_hit_rate: float
    naive_balanced: float  # 1/(classes present): a majority predictor's true balanced acc
    naive_log_loss: float
    persistence_hit_rate: float  # "tomorrow's regime = today's" — the honest bar
    persistence_balanced: float
    n: int
    # Switch-day anatomy: the ONLY days a predictor can beat persistence are the
    # days the regime actually changes (persistence scores 0 on them by
    # construction). These three numbers say where the accuracy really lives.
    n_switch: int = 0        # held-out days where tomorrow != today
    switch_recall: float = 0.0   # model accuracy restricted to those days
    switch_attempts: int = 0     # days the model predicted ANY change at all


@dataclass
class PolicyResult:
    name: str
    total_return: float
    sharpe: float
    max_drawdown: float
    num_trades: int
    total_cost: float


@dataclass
class DailyReport:
    symbol: str
    chosen_window: int
    chosen_k: float
    train_size: int
    test_size: int
    regime_mix: dict[str, float]
    accuracy: AccuracyMetrics
    policies: list[PolicyResult]
    train_best_score: float
    data_hash: str = ""
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Walk-forward core
# --------------------------------------------------------------------------- #
@dataclass
class PolicyContext:
    """What a policy sees at decision time t (only past/present info)."""
    state: str               # today's regime
    prev_pos: float          # yesterday's position (0..1, long/flat)
    p_next: np.ndarray       # model's forecast distribution over next state
    day_index: int


# A policy maps a context to a target position in [0, 1] (long/flat, v1).
Policy = Callable[[PolicyContext], float]


def policy_buy_hold(ctx: PolicyContext) -> float:
    return 1.0


def policy_regime_baseline(ctx: PolicyContext) -> float:
    # bull -> long, bear -> flat, sideways -> hold previous
    if ctx.state == "bull":
        return 1.0
    if ctx.state == "bear":
        return 0.0
    return ctx.prev_pos


# The one place policies are registered. Phase C adds the LLM agent here; it then
# flows through the exact same fill/metrics path as every other policy.
DEFAULT_POLICIES: dict[str, Policy] = {
    "baseline": policy_regime_baseline,
    "buy_hold": policy_buy_hold,
}


class _TransitionCounter:
    """Incremental MLE transition counts over the valid labels seen so far.

    `row(i)` is bit-for-bit what `estimate_transition_matrix(pd.Series(observed))[i]`
    returns when `observed` is every label in STATE_TO_IDX observed so far, in
    order — including the disclosed uniform-row fallback for a state with no
    outgoing transitions yet. Labels that are None/unknown are skipped exactly
    as the from-scratch estimator skips them (the next valid label chains to
    the last valid one). The walk-forward updates this in O(1) per day instead
    of re-counting the whole prefix, so a 20-year history evaluates in well
    under a second instead of ~15 s, with identical output.
    """

    def __init__(self) -> None:
        n_states = len(STATE_ORDER)
        self.counts = np.zeros((n_states, n_states))
        self.n_observed = 0
        self._last: int | None = None

    def observe(self, label: str | None) -> None:
        if label not in STATE_TO_IDX:
            return
        idx = STATE_TO_IDX[label]
        if self._last is not None:
            self.counts[self._last, idx] += 1
        self._last = idx
        self.n_observed += 1

    def row(self, idx: int) -> np.ndarray:
        row = self.counts[idx]
        row_sum = row.sum()
        if row_sum > 0:
            return row / row_sum
        n_states = len(STATE_ORDER)
        return np.ones(n_states) / n_states


class _WalkResult(TypedDict):
    """What one `_walk_forward` pass hands back (one entry per scored day)."""
    pred_probs: list[np.ndarray]
    actual_idx: list[int]
    cur_idx: list[int]
    positions: dict[str, list[float]]
    market_rets: list[float]
    cost_rate: float
    states_traded: list[str | None]


def _walk_forward(
    returns: pd.Series,
    states: list[str | None],
    start: int,
    end: int,
    fee_pct: float,
    slippage_pct: float,
    policies: dict[str, Policy] | None = None,
) -> _WalkResult:
    """Walk t in [start, end): predict state_{t+1}, trade into r_{t+1}.

    Every policy is a pluggable function evaluated through the SAME loop and the
    SAME downstream metrics (`_policy_metrics`) — one engine, no duplicated fill
    math. P is estimated only from states up to and including the current day t,
    so there is no lookahead.
    """
    policies = policies if policies is not None else DEFAULT_POLICIES
    cost_rate = (fee_pct + slippage_pct) / 100.0

    pred_probs: list[np.ndarray] = []
    actual_idx: list[int] = []
    cur_idx: list[int] = []  # today's state, for the persistence baseline

    positions: dict[str, list[float]] = {name: [] for name in policies}
    prev_pos: dict[str, float] = {name: 0.0 for name in policies}
    market_rets: list[float] = []

    r = returns.to_numpy()
    n = len(r)

    # Transition counts accumulate day by day instead of being rebuilt from the
    # whole prefix at every step (which made the walk quadratic: ~15 s per
    # config grid on a 20-year history). Everything before `start` is primed
    # first so the estimate at day t is over exactly the labels up to t.
    if start < 0:
        raise ValueError("start must be >= 0 (a negative slice would prime the tail twice)")
    counter = _TransitionCounter()
    for s in states[:start]:
        counter.observe(s)

    for t in range(start, min(end, n - 1)):
        cur = states[t]
        counter.observe(cur)
        nxt = states[t + 1]
        if cur is None or nxt is None or cur not in STATE_TO_IDX or nxt not in STATE_TO_IDX:
            continue

        # --- prediction (uses only states up to and including t) ---
        if counter.n_observed < 2:
            continue
        dist = counter.row(STATE_TO_IDX[cur])
        pred_probs.append(dist)
        actual_idx.append(STATE_TO_IDX[nxt])
        cur_idx.append(STATE_TO_IDX[cur])

        # --- positions, decided at t from state_t (one engine, all policies) ---
        for name, fn in policies.items():
            # A policy may own/mutate its input, never the accuracy evidence or
            # another policy's forecast.
            ctx = PolicyContext(state=cur, prev_pos=prev_pos[name], p_next=dist.copy(), day_index=t)
            value = fn(ctx)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"policy {name!r} must return a real exposure in [0, 1]")
            try:
                pos = float(value)
            except (ValueError, OverflowError) as error:
                raise ValueError(f"policy {name!r} returned an invalid exposure") from error
            if not math.isfinite(pos) or not 0.0 <= pos <= 1.0:
                raise ValueError(f"policy {name!r} must return a finite exposure in [0, 1]")
            positions[name].append(pos)
            prev_pos[name] = pos

        market_rets.append(float(r[t + 1]))

    return {
        "pred_probs": pred_probs,
        "actual_idx": actual_idx,
        "cur_idx": cur_idx,
        "positions": positions,
        "market_rets": market_rets,
        "cost_rate": cost_rate,
        "states_traded": [states[t] for t in range(start, min(end, n - 1))],
    }


def _accuracy(
    pred_probs: list[np.ndarray],
    actual_idx: list[int],
    train_freq: np.ndarray,
    cur_idx: list[int] | None = None,
) -> AccuracyMetrics:
    if not pred_probs:
        return AccuracyMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    n_states = len(STATE_ORDER)
    cur_idx = cur_idx if cur_idx is not None else [None] * len(actual_idx)
    hits = 0
    ll = 0.0
    naive_hits = 0
    naive_ll = 0.0
    naive_pred = int(np.argmax(train_freq))
    per_total = np.zeros(n_states)
    per_correct = np.zeros(n_states)
    persist_correct = np.zeros(n_states)
    persist_hits = 0
    n_switch = 0
    switch_hits = 0
    switch_attempts = 0
    for dist, actual, cur in zip(pred_probs, actual_idx, cur_idx):
        pred = int(np.argmax(dist))
        per_total[actual] += 1
        if pred == actual:
            hits += 1
            per_correct[actual] += 1
        ll += -math.log(max(float(dist[actual]), _EPS))
        if naive_pred == actual:
            naive_hits += 1
        naive_ll += -math.log(max(float(train_freq[actual]), _EPS))
        if cur is not None and cur == actual:  # persistence: predict today's state
            persist_hits += 1
            persist_correct[actual] += 1
        if cur is not None:
            if actual != cur:               # a real regime change — the contested days
                n_switch += 1
                if pred == actual:
                    switch_hits += 1
            if pred != cur:                 # the model dared to predict a change
                switch_attempts += 1
    n = len(actual_idx)
    # balanced accuracy = mean per-class recall over classes that actually occur.
    # Predicting only the majority class scores ~1/n_states here, so this metric
    # refuses to reward the degenerate "always sideways" model.
    recalls = [per_correct[c] / per_total[c] for c in range(n_states) if per_total[c] > 0]
    balanced = float(np.mean(recalls)) if recalls else 0.0
    p_recalls = [persist_correct[c] / per_total[c] for c in range(n_states) if per_total[c] > 0]
    persist_balanced = float(np.mean(p_recalls)) if p_recalls else 0.0
    # A training-majority class absent from test earns no recall at all.
    naive_balanced = (1.0 / len(recalls)
                      if recalls and per_total[naive_pred] > 0 else 0.0)
    return AccuracyMetrics(
        hit_rate=hits / n,
        balanced_accuracy=balanced,
        log_loss=ll / n,
        naive_hit_rate=naive_hits / n,
        naive_balanced=naive_balanced,
        naive_log_loss=naive_ll / n,
        persistence_hit_rate=persist_hits / n,
        persistence_balanced=persist_balanced,
        n=n,
        n_switch=n_switch,
        switch_recall=(switch_hits / n_switch) if n_switch else 0.0,
        switch_attempts=switch_attempts,
    )


def _policy_metrics(name: str, positions: list[float], market_rets: list[float], cost_rate: float) -> PolicyResult:
    """Net-of-cost metrics for one policy's daily positions.

    `positions` are target weights. Cost is charged on |pos - prev| only, so a
    weight held at e.g. 0.5 is implicitly rebalanced back to 0.5 every bar for
    free, and a position still open on the last day is not charged an exit.
    This is exact for exposures of 0 and 1 (baseline, buy_hold) apart from the
    open exit; it flatters a fractional policy such as the LLM agent.
    """
    if not positions:
        return PolicyResult(name, 0.0, 0.0, 0.0, 0, 0.0)
    equity = 1.0
    eq = []
    strat_rets = []
    total_cost = 0.0
    trades = 0
    prev = 0.0
    for pos, mret in zip(positions, market_rets):
        turnover = abs(pos - prev)
        cost = turnover * cost_rate
        if turnover > 0:
            trades += 1
        total_cost += cost
        sr = pos * mret - cost
        equity *= 1.0 + sr
        eq.append(equity)
        strat_rets.append(sr)
        prev = pos
    eq_s = pd.Series(eq)
    rets = pd.Series(strat_rets)
    total_return = eq_s.iloc[-1] - 1.0
    sharpe = float(rets.mean() / rets.std() * ANN) if rets.std() > 0 else 0.0
    # Capital at inception is a peak too, including before the first loss/fee.
    roll_max = eq_s.cummax().clip(lower=1.0)
    dd = ((eq_s - roll_max) / roll_max).replace([np.inf, -np.inf], np.nan).dropna()
    max_dd = float(dd.min()) if len(dd) else 0.0
    return PolicyResult(name, float(total_return), sharpe, max_dd, trades, float(total_cost))


def _train_freq(states: list[str | None], start: int, end: int) -> np.ndarray:
    counts = np.zeros(len(STATE_ORDER))
    for s in states[start:end]:
        if s in STATE_TO_IDX:
            counts[STATE_TO_IDX[s]] += 1
    total = counts.sum()
    return counts / total if total > 0 else np.ones(len(STATE_ORDER)) / len(STATE_ORDER)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def _validated_closes(history: pd.DataFrame) -> pd.Series:
    if not isinstance(history, pd.DataFrame) or not history.columns.is_unique:
        raise ValueError("history must be a DataFrame with unique columns")
    if not isinstance(history.index, pd.DatetimeIndex) or history.index.hasnans:
        raise ValueError("history must have non-missing datetime timestamps")
    if not history.index.is_unique or not history.index.is_monotonic_increasing:
        raise ValueError("history timestamps must be unique and sorted ascending")
    if "Close" not in history.columns:
        raise ValueError("history must contain a Close column")
    closes = history["Close"]
    if not isinstance(closes, pd.Series):
        raise ValueError("Close must be one column, not one per ticker; flatten the columns first")
    if closes.dtype.kind not in "iuf":
        raise ValueError("Close prices must be real numeric values")
    closes = closes.astype(float)
    if not np.isfinite(closes).all() or (closes <= 0).any():
        raise ValueError("Close prices must be finite and positive; missing bars are not imputed")
    return closes


def _validate_controls(
    train_frac: object,
    grid_windows: object,
    grid_k: object,
    fee_pct: object,
    slippage_pct: object,
    min_train: object,
) -> None:
    def finite(value: object) -> bool:
        try:
            return (not isinstance(value, (bool, np.bool_)) and
                    isinstance(value, (int, float, np.integer, np.floating)) and
                    math.isfinite(value))
        except OverflowError:
            return False
    if not finite(train_frac) or not 0 < train_frac < 1:
        raise ValueError("train_frac must be finite and inside (0, 1)")
    def integer(value: object) -> bool:
        # NumPy integers count (as on the float side); bools of either kind do not
        return (not isinstance(value, (bool, np.bool_)) and
                isinstance(value, (int, np.integer)))
    if not integer(min_train) or min_train < 2:
        raise ValueError("min_train must be an integer >= 2")
    def iterable(value: object) -> bool:
        # a bare 20 is refused as a bad grid below, not with a TypeError
        try:
            iter(value)
        except TypeError:
            return False
        return True
    if not iterable(grid_windows) or not grid_windows or any(not integer(w) or w < 2
                                                             for w in grid_windows):
        raise ValueError("grid_windows must contain integers >= 2")
    if not iterable(grid_k) or not grid_k or any(not finite(k) or k < 0 for k in grid_k):
        raise ValueError("grid_k must contain finite nonnegative values")
    if any(not finite(c) or c < 0 for c in (fee_pct, slippage_pct)):
        raise ValueError("cost percentages must be finite and nonnegative")
    if float(fee_pct) + float(slippage_pct) >= 100:
        raise ValueError("combined one-way cost must be below 100 percent")


def _materialised_grid(grid: object) -> object:
    if isinstance(grid, (str, bytes)):
        return grid
    try:
        return tuple(grid)
    except TypeError:
        return grid


def _validate_policies(policies: dict[str, Policy]) -> None:
    if (not policies or any(not isinstance(name, str) for name in policies)
            or any(not callable(fn) for fn in policies.values())):
        raise ValueError("policies must be a non-empty mapping of str names to callables")


def _validate_symbol(symbol: str) -> None:
    # save_run_record builds the record's filename from the symbol; a non-string
    # only failed there, after the whole evaluation (and any agent calls) had run.
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("symbol must be a non-empty string")


def evaluate(
    history: pd.DataFrame,
    symbol: str = "BTC-USD",
    train_frac: float = 0.7,
    grid_windows: tuple[int, ...] = (10, 20, 30),
    grid_k: tuple[float, ...] = (0.2, 0.35, 0.5, 0.75),
    fee_pct: float = 0.3,
    slippage_pct: float = 0.5,
    min_train: int = 60,
    policies: dict[str, Policy] | None = None,
) -> DailyReport:
    """Daily walk-forward eval with a real train/test split (R1, R3-R6).

    Hyperparameters (window, k) are selected on the TRAIN region. Only
    configurations with at least two regimes that each hold >= 10% of train days
    compete; they are ranked by BALANCED accuracy (not hit-rate), and a tie goes
    to the earliest grid entry. If none qualifies, the least-collapsed
    configuration (smallest majority share) is reported with a warning.

    All reported accuracy and trading metrics are on the held-out TEST
    region the selection never touched. `policies` defaults to baseline +
    buy_hold; Phase C injects the LLM agent here without touching the engine.
    """
    policies = policies if policies is not None else DEFAULT_POLICIES
    # An ndarray cannot be truth-tested and a generator is spent by one pass, so
    # each grid is held as a tuple first. A str stays whole and a non-iterable
    # stays as given: _validate_controls refuses both with the grid's message.
    grid_windows, grid_k = (_materialised_grid(g) for g in (grid_windows, grid_k))
    _validate_controls(train_frac, grid_windows, grid_k, fee_pct, slippage_pct, min_train)
    _validate_policies(policies)
    _validate_symbol(symbol)
    # Do not let fixed-width NumPy arithmetic wrap costs during later walks.
    fee_pct, slippage_pct = float(fee_pct), float(slippage_pct)
    # Python ints from here on, so DailyReport.chosen_window serialises to JSON
    min_train = int(min_train)
    grid_windows = tuple(int(w) for w in grid_windows)
    # .item(), not float(): a Python 1 given as k stays the int the record shows
    grid_k = tuple(k.item() if isinstance(k, np.generic) else k for k in grid_k)
    closes = _validated_closes(history)
    returns = closes.pct_change(fill_method=None).iloc[1:]
    if not np.isfinite(returns).all():
        raise ValueError("Close prices produced non-finite returns")
    n = len(returns)
    if n < min_train + 30:
        raise ValueError(f"Not enough history: {n} returns (need at least "
                         f"{min_train + 30}: min_train={min_train} plus 30)")

    split = int(n * train_frac)
    if split <= min_train + 1:
        raise ValueError(
            f"Train region too small: split={split} <= min_train={min_train}. "
            "Increase train_frac or use a longer history."
        )
    if split >= n - 1:
        raise ValueError(f"Test region empty: split={split} >= n-1={n - 1}. Lower train_frac.")
    # A window longer than the history can never label a day (and 2**63 overflows
    # pandas rolling), so it is skipped; only a grid with no usable window is refused.
    usable_windows = tuple(w for w in grid_windows if w <= n)
    if not usable_windows:
        raise ValueError(f"every grid window is longer than the {n} returns in the history "
                         f"(shortest: {min(grid_windows)})")
    warnings: list[str] = []

    # --- 1. select (window, k) on TRAIN only ---
    # Two traps to avoid:
    #  (a) raw hit-rate rewards always-predict-majority -> never trades;
    #  (b) balanced accuracy is trivially 1.0 if a config collapses everything to
    #      ONE state (only one class to "balance").
    # So: only configs that produce >=2 well-represented regimes (each >=10% of
    # train days) may compete, ranked by balanced accuracy. If none qualify, the
    # asset is effectively single-regime at these thresholds — an honest finding —
    # and we fall back to the least-collapsed config with a loud warning.
    candidates = []
    for w in usable_windows:
        for k in grid_k:
            states = causal_states(returns, w, k)
            # split-1 so the last predicted target (states[t+1]) stays strictly
            # inside the train region — no test-region label nudges selection.
            wf = _walk_forward(returns, states, min_train, split - 1, fee_pct, slippage_pct)
            tf = _train_freq(states, min_train, split)
            acc = _accuracy(wf["pred_probs"], wf["actual_idx"], tf)
            if acc.n == 0:
                continue
            # tf is a share of LABELLED days; a long window leaves warm-up days of
            # the region unlabelled, and the 10% floor is over all train days.
            # Compared in days, not as share-times-share: (22/200) * (200/220) is
            # 0.0999... in floating point although 22 of 220 days is exactly 10%.
            # Day counts are whole numbers, so 1e-9 of a day only absorbs rounding.
            labelled = sum(s in STATE_TO_IDX for s in states[min_train:split])
            floor_days = 0.10 * (split - min_train) - 1e-9
            n_meaningful = int((tf * labelled >= floor_days).sum())
            candidates.append(
                {"w": w, "k": k, "score": acc.balanced_accuracy, "max_share": float(tf.max()),
                 "n_meaningful": n_meaningful}
            )

    if not candidates:
        raise ValueError("No valid (window, k) configuration produced predictions on train")

    diverse = [c for c in candidates if c["n_meaningful"] >= 2]
    if diverse:
        best = max(diverse, key=lambda c: c["score"])
    else:
        best = min(candidates, key=lambda c: c["max_share"])
        warnings.append(
            "No (window, k) produced >=2 well-represented regimes on train: this asset is "
            "effectively single-regime at these thresholds. Reporting the least-collapsed config; "
            "treat the regime signal as weak/uninformative (a valid finding)."
        )

    w, k = best["w"], best["k"]
    train_best_score = best["score"]
    # Windows longer than the history, or whose warm-up leaves no labelled train
    # day for any k, dropped out of the grid above; tell the reader which.
    skipped_windows = sorted(set(grid_windows) - {c["w"] for c in candidates})
    if skipped_windows:
        warnings.append(
            f"Grid window(s) {', '.join(str(sw) for sw in skipped_windows)} produced no train "
            "prediction and were not considered in the selection."
        )

    # --- 2. report on held-out TEST with the chosen config ---
    states = causal_states(returns, w, k)
    wf = _walk_forward(returns, states, split, n, fee_pct, slippage_pct, policies=policies)
    train_freq = _train_freq(states, min_train, split)
    accuracy = _accuracy(wf["pred_probs"], wf["actual_idx"], train_freq, wf["cur_idx"])
    # train_size reports the whole region; a long window labels only its tail.
    unlabelled = sum(s is None for s in states[min_train:split])
    if unlabelled > 0:
        warnings.append(
            f"Only {split - min_train - unlabelled} of {split - min_train} train days could be "
            f"labelled with window={w}: the selection score comes from those days only and is "
            "not comparable with shorter windows scored on all of them."
        )

    policy_results = [
        _policy_metrics(name, wf["positions"][name], wf["market_rets"], wf["cost_rate"])
        for name in wf["positions"]
    ]

    # regime mix on test
    traded = [s for s in wf["states_traded"] if s in STATE_TO_IDX]
    mix = {}
    if traded:
        vc = pd.Series(traded).value_counts(normalize=True)
        mix = {str(kk): float(v) for kk, v in vc.items()}

    # --- 3. validation / honesty gates ---
    if mix and max(mix.values()) > 0.80:
        dom = max(mix, key=mix.get)
        warnings.append(f"Regime mix imbalanced: '{dom}' is {mix[dom]:.0%} of test days (>80%).")
    if accuracy.n and accuracy.hit_rate <= accuracy.naive_hit_rate:
        warnings.append(
            f"Model does NOT beat the naive (majority) predictor on test "
            f"(model {accuracy.hit_rate:.1%} vs naive {accuracy.naive_hit_rate:.1%}). "
            "This is a valid, honest finding."
        )
    if accuracy.n and accuracy.balanced_accuracy <= accuracy.persistence_balanced + 0.02:
        warnings.append(
            f"Markov model barely beats persistence ('tomorrow = today'): "
            f"balanced-acc {accuracy.balanced_accuracy:.1%} vs persistence "
            f"{accuracy.persistence_balanced:.1%}. The transition matrix is adding little "
            "beyond regime autocorrelation — high accuracy here is mostly persistence, not skill."
        )
    # the margin mirrors diagnose-cli's WORSE verdict (app/cli/diagnose.py)
    if accuracy.n and accuracy.balanced_accuracy < accuracy.persistence_balanced - 0.02:
        warnings.append(
            f"Markov model is WORSE than persistence: balanced-acc "
            f"{accuracy.balanced_accuracy:.1%} vs persistence {accuracy.persistence_balanced:.1%}. "
            'The "barely beats" note above does not apply: the model scored below the '
            "persistence bar on balanced accuracy. A few days in a rare class can move this "
            "figure, so check the counts before reading its size."
        )

    if train_best_score - accuracy.balanced_accuracy > 0.10:
        warnings.append(
            f"Possible overfit: train balanced-acc {train_best_score:.1%} vs test "
            f"{accuracy.balanced_accuracy:.1%} (gap > 10pp)."
        )
    if len(set(traded)) <= 1:
        warnings.append("Constant-regime test window: comparison not meaningful.")
    if accuracy.n < 30:
        warnings.append(
            f"Only {accuracy.n} held-out test prediction(s) (<30): every accuracy and trading "
            "number in this report is a small-sample estimate, and a Sharpe over fewer than two days "
            "is reported as 0."
        )

    # A policy that never left cash shows a flat 0.00% row; beside a falling
    # buy-and-hold that reads as a win, so say it is not a result.
    if accuracy.n > 0:
        for p in policy_results:
            if p.num_trades == 0:
                warnings.append(
                    f"Policy '{p.name}' never took a position on the test window: its 0.00% "
                    "return, 0 Sharpe and 0 drawdown are 0 by construction, not a result."
                )

    # Gate 7 — all accuracy is stay-day credit. The only days any predictor can
    # beat persistence are the days the regime actually changes; a model whose
    # switch recall is zero has, by construction, no skill over persistence no
    # matter how high its hit-rate reads — whether it never tried, or tried and
    # missed every time. Say so in plain language.
    if accuracy.n_switch > 0 and accuracy.switch_recall == 0.0:
        if accuracy.switch_attempts == 0:
            warnings.append(
                f"The model never predicted a regime change (0 switch attempts over "
                f"{accuracy.n} days): its accuracy is entirely stay-day credit, and it scored "
                f"0/{accuracy.n_switch} on the days the regime actually moved. A hit-rate "
                "earned only on stay days is persistence, restated."
            )
        else:
            warnings.append(
                f"The model predicted a change on {accuracy.switch_attempts} day(s) and got "
                f"0 of {accuracy.n_switch} actual changes right: all its accuracy is "
                "stay-day credit. A hit-rate earned only on stay days is persistence, restated."
            )

    # Gate 6 — the agent (if present) acted on low-confidence forecasts.
    # p_next is handed to every policy precisely so a confidence-aware agent
    # could flag uncertainty; the rule-based policies ignore it. When the
    # model's own forecast is near-uniform, the most-likely next regime is barely
    # better than a coin-flip, so any agent decision rests on noise. Like every
    # other gate this only APPENDS a caveat — it never overrides the numeric row
    # and never auto-routes to a human.
    if "agent" in policies and wf["pred_probs"]:
        n_states = len(STATE_ORDER)
        conf_floor = 1.0 / n_states + 0.15  # "barely favors any state" threshold
        low_conf = sum(1 for d in wf["pred_probs"] if float(np.max(d)) < conf_floor)
        frac = low_conf / len(wf["pred_probs"])
        if frac >= 0.25:
            warnings.append(
                f"Agent acted on low-confidence forecasts on {frac:.0%} of test days "
                f"(most-likely next regime below {conf_floor:.0%}): treat the agent row "
                "as weak/uninformative on those days (a valid, honest finding)."
            )

    return DailyReport(
        symbol=symbol,
        chosen_window=w,
        chosen_k=k,
        train_size=split - min_train,  # size of the walked train REGION [min_train, split)
                                       # (the selection walk makes one fewer prediction:
                                       # its last target must stay inside the region)
        test_size=accuracy.n,          # test predictions actually evaluated
        regime_mix=mix,
        accuracy=accuracy,
        policies=policy_results,
        train_best_score=train_best_score,
        data_hash=history_hash(history),
        warnings=warnings,
    )


def format_daily_report(r: DailyReport) -> str:
    # `"  " + ", ".join(...) or "(none)"` never showed the fallback: the
    # two-space prefix made the left operand truthy even for an empty mix.
    mix_line = (
        "  " + ", ".join(f"{s}={p:.1%}" for s, p in r.regime_mix.items())
        if r.regime_mix else "  (none)"
    )
    lines = [
        f"=== Daily Evaluation: {r.symbol} ===",
        f"Train days: {r.train_size}  |  Test days: {r.test_size}  |  "
        f"Chosen window={r.chosen_window}, k={r.chosen_k}",
    ]
    if r.data_hash:
        lines.append(f"Data hash: {r.data_hash[:12]} (reproducible)")
    lines += [
        "",
        "--- Regime mix (test) ---",
        mix_line,
        "",
        "--- Prediction accuracy (held-out test) ---",
        f"  Model        hit-rate: {r.accuracy.hit_rate:.1%}   balanced-acc: {r.accuracy.balanced_accuracy:.1%}   log-loss: {r.accuracy.log_loss:.3f}",
        f"  Naive(major) hit-rate: {r.accuracy.naive_hit_rate:.1%}   balanced-acc: {r.accuracy.naive_balanced:.1%}   log-loss: {r.accuracy.naive_log_loss:.3f}",
        f"  Persistence  hit-rate: {r.accuracy.persistence_hit_rate:.1%}   balanced-acc: {r.accuracy.persistence_balanced:.1%}   (tomorrow = today)",
        f"  (n={r.accuracy.n}, train best balanced-acc={r.train_best_score:.1%})",
        "",
        "--- Switch days (the only days skill could exist) ---",
        f"  regime changes: {r.accuracy.n_switch}/{r.accuracy.n} days   "
        f"model recall on them: "
        + (f"{r.accuracy.switch_recall:.1%}" if r.accuracy.n_switch else "n/a")
        + f"   model switch attempts: {r.accuracy.switch_attempts}   "
        f"(persistence scores 0% here by construction)",
        "",
        "--- Trading (test, net of costs) ---",
        f"  {'Policy':<12} {'Return':>10} {'Sharpe':>8} {'MaxDD':>8} {'Trades':>7} {'Cost':>8}",
    ]
    for p in r.policies:
        lines.append(
            f"  {p.name:<12} {p.total_return:>10.2%} {p.sharpe:>8.2f} "
            f"{p.max_drawdown:>8.2%} {p.num_trades:>7} {p.total_cost:>8.2%}"
        )
    lines.append("  (Sharpe is annualised at 252 bars a year for every symbol, including 7-day crypto)")
    if r.warnings:
        lines.append("")
        lines.append("WARNINGS:")
        lines.extend(f"  - {w}" for w in r.warnings)
    return "\n".join(lines)
