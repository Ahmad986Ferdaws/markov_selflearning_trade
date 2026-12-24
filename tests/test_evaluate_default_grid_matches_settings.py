"""evaluate()'s keyword defaults are the Settings defaults.

evaluate-cli passes Settings values explicitly, but a direct call of
evaluate(history) (tests, notebooks, studies) relies on the function's own
defaults. The grid_k default in app/services/evaluation.py was
(0.3, 0.5, 0.75) while EVAL_GRID_K in app/config.py is "0.2,0.35,0.5,0.75",
so a direct call could not select the published k=0.2 at all. These
assertions tie every evaluate() default to the Settings field it mirrors, as
tests/test_regime_defaults_match_settings.py does for the regime functions.

Offline and deterministic: the behaviour test reads the pinned BTC snapshot.
"""

from __future__ import annotations

import inspect

import pandas as pd

from app.config import Settings
from app.services.evaluation import evaluate

F = Settings.model_fields


def _default(name: str):
    return inspect.signature(evaluate).parameters[name].default


def test_grid_k_default_is_the_eval_grid_k_setting():
    assert _default("grid_k") == tuple(float(x) for x in F["eval_grid_k"].default.split(","))


def test_grid_windows_default_is_the_eval_grid_windows_setting():
    assert _default("grid_windows") == tuple(
        int(x) for x in F["eval_grid_windows"].default.split(","))


def test_train_frac_default_is_the_eval_train_frac_setting():
    assert _default("train_frac") == F["eval_train_frac"].default


def test_cost_defaults_are_the_fee_and_slippage_settings():
    assert _default("fee_pct") == F["fee_pct"].default
    assert _default("slippage_pct") == F["slippage_pct"].default


def test_a_bare_call_on_the_pinned_btc_snapshot_selects_the_headline_config():
    history = pd.read_pickle("data/snapshots/BTC-USD_3y.pkl")

    rep = evaluate(history)

    assert rep.chosen_window == 30
    assert rep.chosen_k == 0.2
    assert rep.data_hash.startswith("4a150b23")
