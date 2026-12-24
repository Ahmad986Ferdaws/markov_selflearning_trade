"""The kalman defaults the published walk-forward depends on.

docs/20-kalman-pairs.md publishes some of these defaults and its results table
was produced with all of them, but the real walk-forward takes about two
minutes and is not in the suite. Changing a default (cooldown 5 -> 4,
rehedge_threshold 0.10 -> 0.20, AdaptiveQ.m_max 4.0 -> 5.0, the CLI's default
pair, ...) therefore passed every test while silently un-publishing the table.
These are pins, not opinions: a deliberate change must update this file and
re-run the study.
"""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path

import kalman
from kalman import cli as kalman_cli
from kalman import research
from kalman.core import AdaptiveQ
from kalman.ledger import CostConfig, HedgeMode, LedgerConfig, PriceModel
from kalman.research import WalkForwardConfig
from kalman.strategy import StrategyConfig

ROOT = Path(kalman.__file__).resolve().parent.parent


def _defaults(func) -> dict:
    return {name: p.default for name, p in inspect.signature(func).parameters.items()
            if p.default is not inspect.Parameter.empty}


def test_strategy_config_defaults():
    assert dataclasses.asdict(StrategyConfig()) == {
        "entry_z": 2.0, "exit_z": 0.5, "stop_z": 4.0, "warmup": 60,
        "max_holding": 60, "cooldown": 5, "beta_min": -5.0, "beta_max": 5.0,
    }


def test_cost_config_defaults():
    assert dataclasses.asdict(CostConfig()) == {
        "commission_bps": 1.0, "half_spread_bps": 2.0, "slippage_bps": 2.0,
        "borrow_bps_pa": 25.0, "financing_bps_pa": 0.0, "bars_per_year": 252,
    }


def test_ledger_config_defaults():
    cfg = LedgerConfig()
    assert (cfg.capital, cfg.gross_target, cfg.max_gross) == (100_000.0, 100_000.0, 200_000.0)
    assert cfg.price_model is PriceModel.LOG
    assert cfg.hedge_mode is HedgeMode.FREEZE
    assert cfg.rehedge_threshold == 0.10
    assert cfg.costs == CostConfig()
    assert [f.name for f in dataclasses.fields(LedgerConfig)] == [
        "capital", "gross_target", "max_gross", "price_model", "hedge_mode",
        "rehedge_threshold", "costs"]


def test_adaptive_q_field_defaults():
    defaults = {f.name: f.default for f in dataclasses.fields(AdaptiveQ)
                if f.default is not dataclasses.MISSING}
    assert defaults == {"gamma": 1.0, "m_min": 0.25, "m_max": 4.0, "window": 20}


def test_walk_forward_config_defaults():
    assert dataclasses.asdict(WalkForwardConfig()) == {
        "train": 1000, "validation": 250, "test": 250, "expanding": True,
        "entry_exit_grid": ((1.5, 0.5), (2.0, 0.5), (2.5, 1.0)),
    }


def test_signal_and_health_function_defaults():
    assert _defaults(research._causal_z) == {"window": 60}
    assert _defaults(research.signals_rolling_ols)["window"] == 120
    assert _defaults(research.signals_ew_ols)["lam"] == 0.99
    assert _defaults(research.health_from_signal) == {
        "window": 40, "z2_limit": 2.5, "cusum_k": 0.5, "cusum_h": 15.0}


def test_bootstrap_and_calibration_defaults():
    assert _defaults(research.sharpe_ci_block_bootstrap) == {
        "n_boot": 500, "block": 20, "seed": 0, "bars_per_year": 252}
    assert _defaults(research.calibrate) == {
        "q_betas": (1e-7, 1e-6, 1e-5, 1e-4), "rs": (1e-5, 1e-4, 1e-3, 1e-2),
        "q_alpha_frac": 0.1}


def test_the_cli_pair_commands_default_to_spy_qqq():
    assert _defaults(kalman_cli.pairs) == {"s1": "SPY", "s2": "QQQ"}
    assert _defaults(kalman_cli.walkforward) == {"s1": "SPY", "s2": "QQQ"}


def test_docs_20_still_publishes_the_same_defaults():
    text = (ROOT / "docs" / "20-kalman-pairs.md").read_text(encoding="utf-8")
    section = text.split("## Defaults", 1)[1].split("\n## ", 1)[0]
    section = " ".join(section.split())           # the paragraph may be re-wrapped
    for published in ("entry z 2.0 / exit 0.5 / stop 4.0", "warm-up 60", "borrow 25bp/yr",
                      "(1.5, 0.5), (2.0, 0.5), (2.5, 1.0)"):
        assert published in section, published
