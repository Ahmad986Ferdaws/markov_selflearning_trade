"""Markov regime model — Phase 0 standalone module."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

StateLabel = Literal["bull", "bear", "sideways"]
STATE_ORDER: tuple[StateLabel, ...] = ("bull", "bear", "sideways")
STATE_TO_IDX = {s: i for i, s in enumerate(STATE_ORDER)}


@dataclass
class RegimeFeature:
    state: StateLabel
    p_next: dict[str, float]


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    returns: pd.Series
    states: pd.Series
    annual_return: float
    annual_sharpe: float
    max_drawdown: float
    regime_mix: dict[str, float]
    sparse_warnings: list[str]


def label_state(mean_val: float, std_val: float, k: float = 0.5) -> str | None:
    """Single source of truth for the bull/bear/sideways rule (z-score based).

    Causal by construction: caller passes a TRAILING-window mean and std, so the
    label at time t uses only data up to t (no lookahead). Returns None during
    the warmup window where mean/std are undefined.
    """
    if mean_val is None or std_val is None or np.isnan(mean_val) or np.isnan(std_val):
        return None
    if std_val <= 0:
        return "sideways"
    if mean_val > k * std_val:
        return "bull"
    if mean_val < -k * std_val:
        return "bear"
    return "sideways"


def define_states(
    returns: pd.Series,
    window: int = 20,
    k: float = 0.5,
    mode: str = "zscore",
    bull_thresh: float = 0.02,
    bear_thresh: float = -0.02,
) -> pd.Series:
    """Label each day bull / bear / sideways.

    mode="zscore" (default): rolling mean vs +/- k * rolling std — adapts to the
    asset's own volatility so the model actually changes state (fixed +/-2%/day
    thresholds left BTC in 'sideways' ~99% of the time). mode="absolute" keeps
    the old fixed-threshold behavior for backward compatibility.

    HONESTY NOTE: in zscore mode, ``bull_thresh``/``bear_thresh`` are INERT —
    only ``k`` matters. Passing custom thresholds without mode="absolute" is
    almost certainly a mistake, so it is warned about loudly rather than
    silently ignored (verified: absurd thresholds used to produce byte-identical
    output with no hint).
    """
    return _label_series(returns, window=window, k=k, mode=mode,
                         bull_thresh=bull_thresh, bear_thresh=bear_thresh).dropna().astype(str)


def _label_series(
    returns: pd.Series,
    window: int,
    k: float,
    mode: str,
    bull_thresh: float,
    bear_thresh: float,
) -> pd.Series:
    """Full-length per-day label on `returns.index`; missing during warm-up.

    `define_states` is this with the warm-up rows dropped. The walk-forward
    backtest uses the full-length form so it can label the series ONCE and
    read the causal label at each step positionally, instead of re-labelling
    the whole prefix at every step (a trailing-window label at day t depends
    only on returns up to t, so the prefix and full-series labels agree).
    """
    if mode not in ("zscore", "absolute"):
        # the else branch below would silently treat any other string as absolute
        raise ValueError(f"regime mode must be 'zscore' or 'absolute', got {mode!r}")
    # regime_feature's rules, for define_states and the backtest too: a window
    # below 2 labels nothing, and k=nan / k<0 pin every label to one state.
    # Absolute mode never reads k, so it is only checked in zscore mode.
    if not (isinstance(window, (int, np.integer)) and not isinstance(window, (bool, np.bool_))
            and window >= 2):
        raise ValueError(f"regime window must be an integer >= 2, got {window!r}")
    if mode == "zscore" and not (np.isfinite(k) and k >= 0):
        raise ValueError(f"regime k must be finite and non-negative, got {k!r}")
    if mode == "zscore" and (bull_thresh, bear_thresh) != (0.02, -0.02):
        logger.warning(
            "define_states: bull_thresh/bear_thresh (%s/%s) are IGNORED in "
            "zscore mode — pass mode='absolute' to use fixed thresholds, or "
            "tune `k` instead.", bull_thresh, bear_thresh,
        )
    rolling = returns.rolling(window=window, min_periods=window).mean()
    if mode == "zscore":
        roll_std = returns.rolling(window=window, min_periods=window).std()
        labels = [label_state(m, s, k) for m, s in zip(rolling, roll_std)]
        states = pd.Series(labels, index=returns.index, dtype=object)
    else:
        # NaN fails every mask (those days silently drop out) and an inverted
        # pair lets the bear mask overwrite bull and leaves no sideways day
        if not (np.isfinite(bull_thresh) and np.isfinite(bear_thresh) and bear_thresh < bull_thresh):
            raise ValueError("absolute mode needs finite thresholds with bear_thresh < bull_thresh, "
                             f"got bull={bull_thresh!r}, bear={bear_thresh!r}")
        states = pd.Series(index=returns.index, dtype=object)
        states[rolling >= bull_thresh] = "bull"
        states[rolling <= bear_thresh] = "bear"
        states[(rolling > bear_thresh) & (rolling < bull_thresh)] = "sideways"
    return states


def estimate_transition_matrix(states: pd.Series) -> np.ndarray:
    """MLE transition counts; rows sum to 1.

    DISCLOSED FALLBACK: a state with zero observed OUTGOING transitions gets a
    uniform 1/3 row. Downstream argmax then tie-breaks to index 0 ("bull") —
    i.e. on the first-ever appearance of a regime the model "predicts" bull
    from zero evidence. On every scored day of the published studies this
    branch never fired (per-step self-probability >= 0.600 across all 16,773
    held-out decisions — results/logic_depth); docs/16's early-BTC -0.167 is
    the one recorded firing, on a 2-day class in a sub-period run.
    """
    n = len(STATE_ORDER)
    counts = np.zeros((n, n))
    labels = states.astype(str).tolist()
    for i in range(len(labels) - 1):
        if labels[i] not in STATE_TO_IDX or labels[i + 1] not in STATE_TO_IDX:
            continue
        counts[STATE_TO_IDX[labels[i]], STATE_TO_IDX[labels[i + 1]]] += 1
    p = np.zeros((n, n))
    for i in range(n):
        row_sum = counts[i].sum()
        if row_sum > 0:
            p[i] = counts[i] / row_sum
        else:
            p[i] = np.ones(n) / n
    return p


def forecast(p: np.ndarray, current_state: StateLabel, n_steps: int = 1) -> np.ndarray:
    """Chapman-Kolmogorov: distribution after n_steps."""
    # matrix_power inverts P for a negative power (negative "probabilities")
    # and would take True as one step
    if not (isinstance(n_steps, (int, np.integer)) and not isinstance(n_steps, (bool, np.bool_))
            and n_steps >= 0):
        raise ValueError(f"n_steps must be a non-negative integer, got {n_steps!r}")
    idx = STATE_TO_IDX[current_state]
    v = np.zeros(len(STATE_ORDER))
    v[idx] = 1.0
    return v @ np.linalg.matrix_power(p, n_steps)


def stationary_distribution(p: np.ndarray) -> np.ndarray:
    """Solve pi @ P = pi."""
    n = p.shape[0]
    a = np.vstack([p.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1)
    b[-1] = 1.0
    pi, *_ = np.linalg.lstsq(a, b, rcond=None)
    pi = np.maximum(pi, 0)
    return pi / pi.sum()


def sparse_cell_warnings(states: pd.Series, min_count: int = 20) -> list[str]:
    n = len(STATE_ORDER)
    counts = np.zeros((n, n))
    labels = states.astype(str).tolist()
    for i in range(len(labels) - 1):
        if labels[i] in STATE_TO_IDX and labels[i + 1] in STATE_TO_IDX:
            counts[STATE_TO_IDX[labels[i]], STATE_TO_IDX[labels[i + 1]]] += 1
    warnings: list[str] = []
    for i, from_s in enumerate(STATE_ORDER):
        for j, to_s in enumerate(STATE_ORDER):
            if 0 < counts[i, j] < min_count:
                warnings.append(f"Sparse transition {from_s}->{to_s}: {int(counts[i, j])} counts (<{min_count})")
    return warnings


def _close_series(history: pd.DataFrame) -> pd.Series:
    """The close series of a daily history: its Close column, or its only column."""
    closes = history["Close"] if "Close" in history.columns else history.squeeze()
    # squeeze() hands a multi-column frame back unchanged, and a per-ticker
    # (MultiIndex) frame keeps one Close column per ticker; the labelling code
    # would then walk column labels instead of prices
    if not isinstance(closes, pd.Series):
        raise ValueError("history needs one Close column (or a single-column frame), not one per ticker")
    return closes


def regime_feature(
    history: pd.DataFrame,
    window: int = 20,
    k: float = 0.5,
    bull_thresh: float = 0.02,
    bear_thresh: float = -0.02,
    as_of=None,
    mode: str = "zscore",
) -> RegimeFeature:
    """Latest state + one-step forecast from daily close history.

    Point-in-time: when ``as_of`` is given, only daily bars STRICTLY BEFORE the
    as_of date are used. The as_of day's own bar is excluded — an intraday
    timestamp on day D cannot know how day D will close (review found the old
    inclusive slice handed intraday replays the settled close of their own day).
    Without ``as_of``, the latest available state is returned.
    """
    if mode not in ("zscore", "absolute"):
        raise ValueError(f"regime mode must be 'zscore' or 'absolute', got {mode!r}")
    # the same rules regime-cli enforces: a window below 2 labels nothing (so the
    # uniform fallback answers), and k=nan / k<0 pin every label to one state
    if not (isinstance(window, (int, np.integer)) and not isinstance(window, (bool, np.bool_))
            and window >= 2):
        raise ValueError(f"regime window must be an integer >= 2, got {window!r}")
    if not (np.isfinite(k) and k >= 0):
        raise ValueError(f"regime k must be finite and non-negative, got {k!r}")
    closes = _close_series(history)
    if as_of is not None:
        as_of_date = pd.Timestamp(as_of).date()
        closes = closes[[d < as_of_date for d in closes.index.date]]
    returns = closes.pct_change(fill_method=None).dropna()
    states = define_states(returns, window=window, k=k, mode=mode,
                           bull_thresh=bull_thresh, bear_thresh=bear_thresh)
    if len(states) < 2:
        uniform = 1.0 / 3
        return RegimeFeature(state="sideways", p_next={s: uniform for s in STATE_ORDER})
    p = estimate_transition_matrix(states)
    current = states.iloc[-1]
    if current not in STATE_TO_IDX:
        current = "sideways"
    dist = forecast(p, current, n_steps=1)
    return RegimeFeature(
        state=current,  # type: ignore[arg-type]
        p_next={STATE_ORDER[i]: float(dist[i]) for i in range(len(STATE_ORDER))},
    )


def fetch_daily_history(symbol: str, years: int = 3) -> pd.DataFrame:
    data = yf.download(symbol, period=f"{years}y", interval="1d", progress=False, auto_adjust=True)
    if data.empty:
        raise ValueError(f"No data returned for {symbol}")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


def _position_from_state(state: str) -> float:
    """Simple regime strategy: long in bull, flat otherwise."""
    if state == "bull":
        return 1.0
    return 0.0


def walk_forward_backtest(
    history: pd.DataFrame,
    window: int = 20,
    k: float = 0.5,
    bull_thresh: float = 0.02,
    bear_thresh: float = -0.02,
    fee_pct: float = 0.0,
    slippage_pct: float = 0.0,
    min_train: int = 60,
    mode: str = "zscore",
) -> BacktestResult:
    """Long/flat on the previous day's causal label (long only in bull); no
    transition matrix is estimated here. Each step uses the label at t-1, which
    depends only on returns up to t-1 (no lookahead).
    """
    # range(min_train, ...) below indexes by position: a negative start wraps to
    # the tail and scores the last days twice, ahead of every other day
    if not (isinstance(min_train, (int, np.integer)) and not isinstance(min_train, (bool, np.bool_))
            and min_train >= 0):
        raise ValueError(f"min_train must be a non-negative integer, got {min_train!r}")
    if mode not in ("zscore", "absolute"):
        raise ValueError(f"regime mode must be 'zscore' or 'absolute', got {mode!r}")
    # a negative rate pays the strategy on every turn, and the sum below can hide
    # one (150 with -60 adds up to 90); same rule and message as evaluate()
    if any(not np.isfinite(rate) or rate < 0 for rate in (fee_pct, slippage_pct)):
        raise ValueError("cost percentages must be finite and nonnegative")
    # each rate can pass its own check while the pair takes the whole position
    # (or more) on one turn, which sends equity to zero or below; same rule as evaluate()
    if not np.isfinite(fee_pct + slippage_pct) or fee_pct + slippage_pct >= 100:
        raise ValueError("combined one-way cost must be below 100 percent")
    closes = _close_series(history)
    returns = closes.pct_change(fill_method=None).dropna()
    cost_rate = (fee_pct + slippage_pct) / 100.0

    equity = 1.0
    equities: list[float] = []
    idx_list: list[pd.Timestamp] = []
    state_series: list[str] = []
    strat_returns: list[float] = []
    prev_position = 0.0

    # Label the whole series once. At step t the old code re-labelled
    # returns[:t] from scratch and read its last label — quadratic in history
    # length (~14 s on a 20-year snapshot, and run_phase0_report walks twice).
    # A trailing-window label never looks past its own day, so the label at
    # position t-1 of the full series IS the last label of the prefix; we only
    # need a running count of labelled days and the latest labelled state.
    labels = _label_series(returns, window=window, k=k, mode=mode,
                           bull_thresh=bull_thresh, bear_thresh=bear_thresh)
    label_list = labels.tolist()
    valid = labels.notna().to_numpy()
    n_labelled_before: list[int] = []      # labelled days at positions < t
    last_label_before: list[str] = []      # latest labelled state before t ("" until one exists)
    count, latest = 0, ""
    for i in range(len(returns)):
        n_labelled_before.append(count)
        last_label_before.append(latest)
        if valid[i]:
            count += 1
            latest = str(label_list[i])

    for t in range(min_train, len(returns)):
        if n_labelled_before[t] < 10:
            continue
        current_state = last_label_before[t]
        position = _position_from_state(current_state)
        market_r = float(returns.iloc[t])
        turnover = abs(position - prev_position)
        cost = turnover * cost_rate
        strat_r = position * market_r - cost
        equity *= 1.0 + strat_r
        equities.append(equity)
        idx_list.append(returns.index[t])
        state_series.append(current_state)
        strat_returns.append(strat_r)
        prev_position = position

    eq = pd.Series(equities, index=idx_list)
    ret = pd.Series(strat_returns, index=idx_list)
    states = pd.Series(state_series, index=idx_list)

    if len(ret) < 2:
        return BacktestResult(
            equity_curve=eq,
            returns=ret,
            states=states,
            annual_return=0.0,
            annual_sharpe=0.0,
            max_drawdown=0.0,
            regime_mix={},
            sparse_warnings=[],
        )

    ann_factor = np.sqrt(252)
    annual_return = (eq.iloc[-1] ** (252 / len(ret)) - 1) if len(ret) > 0 else 0.0
    sharpe = float(ret.mean() / ret.std() * ann_factor) if ret.std() > 0 else 0.0
    roll_max = eq.cummax().clip(lower=1.0)   # capital at inception is a peak too
    dd = (eq - roll_max) / roll_max
    max_dd = float(dd.min()) if len(dd) else 0.0
    mix = states.value_counts(normalize=True).to_dict() if len(states) else {}

    all_states = labels.dropna().astype(str)   # == define_states(returns, ...)
    warnings = sparse_cell_warnings(all_states)

    return BacktestResult(
        equity_curve=eq,
        returns=ret,
        states=states,
        annual_return=float(annual_return),
        annual_sharpe=sharpe,
        max_drawdown=max_dd,
        regime_mix={str(k): float(v) for k, v in mix.items()},
        sparse_warnings=warnings,
    )


def run_phase0_report(
    symbol: str = "BTC-USD",
    window: int = 20,
    k: float = 0.5,
    bull_thresh: float = 0.02,
    bear_thresh: float = -0.02,
    fee_pct: float = 0.3,
    slippage_pct: float = 0.5,
    years: int = 3,
    mode: str = "zscore",
) -> str:
    """CLI report for Phase 0 acceptance gate.

    Uses the pinned snapshot when one exists (reproducible, offline — same
    policy as evaluate-cli); falls back to a live pull only when no snapshot
    has ever been taken for the symbol.
    """
    # lazy import: data_cache imports fetch_daily_history from this module,
    # so a top-level import here would be circular
    from app.services.data_cache import history_hash, load_or_fetch

    if mode not in ("zscore", "absolute"):
        raise ValueError(f"regime mode must be 'zscore' or 'absolute', got {mode!r}")
    history, source = load_or_fetch(symbol, years=years)
    logger.info("phase0 data source: %s", source)
    returns = history["Close"].pct_change(fill_method=None).dropna()
    states = define_states(returns, window=window, k=k, mode=mode,
                           bull_thresh=bull_thresh, bear_thresh=bear_thresh)
    p = estimate_transition_matrix(states)
    pi = stationary_distribution(p)
    # zscore mode never reads the thresholds, and define_states above has already
    # warned about custom ones; the three calls below get the defaults so that
    # one report carries that warning once, not four times
    bull_fwd, bear_fwd = (0.02, -0.02) if mode == "zscore" else (bull_thresh, bear_thresh)
    feat = regime_feature(history, window=window, k=k, mode=mode,
                          bull_thresh=bull_fwd, bear_thresh=bear_fwd)

    bt_no_cost = walk_forward_backtest(
        history, window=window, k=k, bull_thresh=bull_fwd,
        bear_thresh=bear_fwd, fee_pct=0, slippage_pct=0, mode=mode,
    )
    bt_cost = walk_forward_backtest(
        history,
        window=window,
        k=k,
        bull_thresh=bull_fwd,
        bear_thresh=bear_fwd,
        fee_pct=fee_pct,
        slippage_pct=slippage_pct,
        mode=mode,
    )

    # a state never seen with a successor has a row of 1/3s that
    # estimate_transition_matrix filled in, not estimated; name it under P
    seen_from = set(states.iloc[:-1].astype(str))
    uniform_rows = [s for s in STATE_ORDER if s not in seen_from]

    lines = [
        f"=== Phase 0 Regime Report: {symbol} ===",
        f"Data: {source}",
        f"Data hash: {history_hash(history)[:12]}",
        (f"Labelling: zscore (k={k})" if mode == "zscore"
         else f"Labelling: absolute (bull>={bull_thresh}, bear<={bear_thresh})"),
        (f"Window: {window} days  |  Costs in the with-cost run: "
         f"{fee_pct}% fee + {slippage_pct}% slippage per fill"),
        "",
        "Transition matrix P (rows: from bull, bear, sideways):",
        np.array2string(p, precision=4),
        *(["Uniform fallback rows (no observed transition out of the state; 1/3 each "
           "by construction, not an estimate): " + ", ".join(uniform_rows)] if uniform_rows else []),
        "",
        "Stationary distribution:",
        ", ".join(f"{STATE_ORDER[i]}={pi[i]:.4f}" for i in range(len(STATE_ORDER))),
        "",
        (f"Current regime feature: state={feat.state}, p_next: "
         + ", ".join(f"{s}={feat.p_next[s]:.4f}" for s in STATE_ORDER)),
        "",
        "--- Backtest (walk-forward, no lookahead) ---",
    ]
    if len(bt_cost.returns) < 2:
        # Fewer than two scored steps: walk_forward_backtest returned its
        # all-zero result. Say so, instead of printing Sharpe 0.000 and the
        # cost NOTE (0.0 >= 0.0) for a backtest that never ran, or that scored
        # a single day (one return has no standard deviation to divide by).
        if len(bt_cost.returns) == 1:
            lines.append("Backtest: only 1 scored day — a Sharpe and a drawdown need at least 2; "
                         "use a longer history or a shorter window")
        elif len(returns) <= 60:
            lines.append(f"Backtest: no scored day — {len(returns)} daily returns; "
                         "the walk-forward needs more than min_train=60")
        else:
            # long enough history: the labelling window left too few labelled days
            n_labelled = len(states)
            lines.append(f"Backtest: no scored day — only {n_labelled} of {len(returns)} days "
                         f"could be labelled with window={window}; the walk-forward needs "
                         "at least 10 labelled days before a step is scored")
        lines.append("")
        return "\n".join(lines)
    lines.extend([
        f"No cost  — Sharpe: {bt_no_cost.annual_sharpe:.3f}, Annualized return (252 bars/yr): {bt_no_cost.annual_return:.2%}, MaxDD: {bt_no_cost.max_drawdown:.2%}",
        f"With cost — Sharpe: {bt_cost.annual_sharpe:.3f}, Annualized return (252 bars/yr): {bt_cost.annual_return:.2%}, MaxDD: {bt_cost.max_drawdown:.2%}",
        "Regime mix: " + ", ".join(f"{s}={share:.1%}" for s, share in bt_cost.regime_mix.items()),
        "",
    ])
    if bt_cost.sparse_warnings:
        lines.append("Sparse cell warnings:")
        lines.extend(f"  - {w}" for w in bt_cost.sparse_warnings[:10])
    if not (bt_cost.states == "bull").any():
        # Long only in bull: with no bull day scored there was never a position,
        # so both Sharpe figures are 0 and the cost NOTE below would be noise.
        lines.append(
            "NOTE: the strategy never held a position (no bull day was scored), so both "
            "Sharpe figures are 0 by construction; costs had nothing to act on."
        )
    elif bt_cost.annual_sharpe >= bt_no_cost.annual_sharpe and fee_pct + slippage_pct > 0:
        lines.append("NOTE: Costs should typically lower Sharpe vs no-cost run.")
    return "\n".join(lines)
