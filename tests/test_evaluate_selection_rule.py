"""The (window, k) selection rule evaluate() documents, pinned.

evaluate()'s docstring used to say the configuration is selected "by prediction
hit-rate". The code ranks by BALANCED accuracy, and only among configurations
with at least two regimes that each hold >= 10% of train days; a tie keeps the
earliest grid entry; when none qualifies the least-collapsed configuration is
reported with a warning. These tests script the train-side numbers per
(window, k) so each clause decides the winner on its own.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services import evaluation as ev

DIVERSE = (0.45, 0.35, 0.20)               # three regimes, all well above 10%
FALLBACK_WARNING = "Reporting the least-collapsed config"


def _history(periods: int = 260) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    index = pd.date_range("2022-01-03", periods=periods, freq="D")
    closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.02, periods))
    return pd.DataFrame({"Close": closes}, index=index)


def _script_selection(monkeypatch, script):
    """Make every (window, k) score exactly what `script` says.

    script[(window, k)] = (balanced_accuracy, hit_rate, train regime shares).
    The walk itself still runs for real; only the two numbers the selection
    reads (_accuracy's result and _train_freq's shares) are scripted.
    """
    current: dict = {}
    real_states = ev.causal_states

    def recording_states(returns, window, k):
        current["config"] = (window, k)
        return real_states(returns, window, k)

    def scripted_train_freq(states, start, end):
        return np.array(script[current["config"]][2], dtype=float)

    def scripted_accuracy(pred_probs, actual_idx, train_freq, cur_idx=None):
        balanced, hit_rate, _ = script[current["config"]]
        return ev.AccuracyMetrics(
            hit_rate=hit_rate, balanced_accuracy=balanced, log_loss=1.0,
            naive_hit_rate=0.5, naive_balanced=0.5, naive_log_loss=1.0,
            persistence_hit_rate=0.5, persistence_balanced=0.5, n=len(actual_idx),
        )

    monkeypatch.setattr(ev, "causal_states", recording_states)
    monkeypatch.setattr(ev, "_train_freq", scripted_train_freq)
    monkeypatch.setattr(ev, "_accuracy", scripted_accuracy)


def _chosen(script, grid_windows, grid_k):
    report = ev.evaluate(_history(), symbol="X", grid_windows=grid_windows, grid_k=grid_k,
                         fee_pct=0.0, slippage_pct=0.0)
    return (report.chosen_window, report.chosen_k), report.warnings


def test_higher_balanced_accuracy_wins_even_with_the_lower_hit_rate(monkeypatch):
    script = {
        (10, 0.3): (0.55, 0.95, DIVERSE),      # best hit-rate, worst balanced accuracy
        (10, 0.5): (0.70, 0.60, DIVERSE),      # best balanced accuracy, worst hit-rate
        (20, 0.3): (0.60, 0.90, DIVERSE),
        (20, 0.5): (0.65, 0.80, DIVERSE),
    }
    _script_selection(monkeypatch, script)
    chosen, warnings = _chosen(script, (10, 20), (0.3, 0.5))
    assert chosen == (10, 0.5)
    assert not any(FALLBACK_WARNING in w for w in warnings)


def test_a_tie_keeps_the_first_grid_entry(monkeypatch):
    script = {
        (10, 0.3): (0.50, 0.50, DIVERSE),
        (10, 0.5): (0.70, 0.50, DIVERSE),      # first of the tied leaders in grid order
        (20, 0.3): (0.70, 0.90, DIVERSE),      # same balanced accuracy, better hit-rate, later
        (20, 0.5): (0.70, 0.95, DIVERSE),
    }
    _script_selection(monkeypatch, script)
    chosen, _ = _chosen(script, (10, 20), (0.3, 0.5))
    assert chosen == (10, 0.5)


def test_all_equal_scores_select_the_very_first_configuration(monkeypatch):
    script = {(w, k): (0.60, 0.60, DIVERSE) for w in (10, 20) for k in (0.3, 0.5)}
    _script_selection(monkeypatch, script)
    chosen, _ = _chosen(script, (10, 20), (0.3, 0.5))
    assert chosen == (10, 0.3)


def test_second_regime_at_9_9_percent_cannot_win_but_exactly_10_percent_can(monkeypatch):
    script = {
        # one well-represented regime only: 9.9% and 5.1% are both under the bar.
        # It has the best score AND the smallest majority share, so it would win
        # on either count if it were allowed to compete.
        (10, 0.3): (0.99, 0.99, (0.099, 0.85, 0.051)),
        # second regime at exactly 10%: this one competes
        (20, 0.3): (0.60, 0.60, (0.10, 0.90, 0.0)),
    }
    _script_selection(monkeypatch, script)
    chosen, warnings = _chosen(script, (10, 20), (0.3,))
    assert chosen == (20, 0.3)
    assert not any(FALLBACK_WARNING in w for w in warnings)


def test_no_qualifying_configuration_reports_the_least_collapsed_with_a_warning(monkeypatch):
    script = {
        (10, 0.3): (0.90, 0.90, (0.05, 0.95, 0.0)),
        (10, 0.5): (0.40, 0.40, (0.09, 0.91, 0.0)),      # smallest majority share, lowest score
        (20, 0.3): (0.80, 0.80, (0.02, 0.98, 0.0)),
        (20, 0.5): (0.70, 0.70, (0.0, 1.0, 0.0)),
    }
    _script_selection(monkeypatch, script)
    chosen, warnings = _chosen(script, (10, 20), (0.3, 0.5))
    assert chosen == (10, 0.5)
    assert sum(FALLBACK_WARNING in w for w in warnings) == 1


def test_docstring_names_the_rule_the_code_applies():
    doc = " ".join(ev.evaluate.__doc__.split())
    assert "by prediction hit-rate" not in doc
    for clause in ("BALANCED accuracy", ">= 10% of train days", "earliest grid entry", "least-collapsed"):
        assert clause in doc
