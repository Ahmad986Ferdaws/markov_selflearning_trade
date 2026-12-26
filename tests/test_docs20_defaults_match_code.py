"""docs/20's Defaults section states the walk-forward defaults the code uses.

The section listed capital, gross, entry/exit/stop, warm-up and costs, but
none of the values that decide the published table's fold count and trade
count (fold sizes, max holding, cooldown, baseline windows, the health gate,
the calibration grids, the bootstrap). They are now written out, and every
fragment checked here is built from the code's own defaults, so the paragraph
cannot drift from the code: changing a default without the doc (or the doc
without the code) fails this file. tests/test_kalman_config_defaults.py pins
the values themselves.
"""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path

import pytest

import kalman
from kalman import research
from kalman.core import AdaptiveQ
from kalman.ledger import LedgerConfig
from kalman.research import WalkForwardConfig
from kalman.strategy import StrategyConfig

DOC = Path(kalman.__file__).resolve().parent.parent / "docs" / "20-kalman-pairs.md"
HEADING = "## Defaults (all configurable)"


def _defaults_section() -> str:
    text = DOC.read_text(encoding="utf-8")
    assert HEADING in text, f"{DOC.name} lost the heading {HEADING!r}"
    section = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
    return " ".join(section.split())           # the doc wraps lines; fragments do not


def _defaults(func) -> dict:
    return {name: p.default for name, p in inspect.signature(func).parameters.items()
            if p.default is not inspect.Parameter.empty}


def _power(value: float) -> str:
    """1e-07 -> '1e-7', as the doc writes a grid value."""
    return re.sub(r"e([+-])0*(\d)", r"e\1\2", f"{value:.0e}")


def _grid(values) -> str:
    return "{" + ", ".join(_power(v) for v in values) + "}"


def _fragments() -> list[str]:
    wf, s, ledger = WalkForwardConfig(), StrategyConfig(), LedgerConfig()
    adaptive = {f.name: f.default for f in dataclasses.fields(AdaptiveQ)
                if f.default is not dataclasses.MISSING}
    health = _defaults(research.health_from_signal)
    grid = _defaults(research.calibrate)
    boot = _defaults(research.sharpe_ci_block_bootstrap)
    return [
        f"train {wf.train} / validation {wf.validation} / test {wf.test} bars",
        f"{'expanding' if wf.expanding else 'rolling'} training window",
        f"max holding {s.max_holding} bars",
        f"cooldown {s.cooldown} bars after any exit",
        f"extreme-beta breaker outside [{s.beta_min:g}, {s.beta_max:g}]",
        f"{ledger.hedge_mode.name} hedge mode",
        f"rehedge threshold {ledger.rehedge_threshold:.2f}",
        f"financing {ledger.costs.financing_bps_pa:g} bp",
        f"trailing z-score {_defaults(research._causal_z)['window']} bars",
        f"rolling OLS {_defaults(research.signals_rolling_ols)['window']} bars",
        f"EW forgetting factor {_defaults(research.signals_ew_ols)['lam']:g}",
        f"{health['window']}-bar mean z² limit {health['z2_limit']:g}",
        f"CUSUM k {health['cusum_k']:g} / h {health['cusum_h']:g}",
        f"{adaptive['window']}-bar lagged vol",
        f"gamma {adaptive['gamma']:g}",
        f"multiplier clipped to [{adaptive['m_min']:g}, {adaptive['m_max']:g}]",
        f"q_beta in {_grid(grid['q_betas'])}",
        f"r in {_grid(grid['rs'])}",
        f"q_alpha = {grid['q_alpha_frac']:g} × q_beta",
        f"{boot['n_boot']} resamples",
        f"{boot['block']}-bar blocks",
        f"seed {boot['seed']}",
    ]


@pytest.mark.parametrize("fragment", _fragments())
def test_the_defaults_section_states_this_code_default(fragment):
    assert fragment in _defaults_section()


def test_the_stated_fold_count_follows_from_the_stated_bars_and_the_fold_sizes():
    match = re.search(r"hence (\d+) folds on the ([\d,]+) shared SPY/QQQ bars",
                      _defaults_section())
    assert match, "the Defaults section no longer derives the fold count"
    folds, bars = int(match.group(1)), int(match.group(2).replace(",", ""))
    wf = WalkForwardConfig()
    # walk_forward rolls by `test` while a whole train + validation + test span fits
    assert folds == (bars - wf.train - wf.validation - wf.test) // wf.test + 1


def test_the_signal_functions_share_the_trailing_z_score_window():
    window = _defaults(research._causal_z)["window"]
    for func in (research.signals_static_ols, research.signals_rolling_ols,
                 research.signals_ew_ols):
        assert _defaults(func)["z_window"] == window


def test_the_first_defaults_paragraph_is_unchanged():
    assert _defaults_section().startswith(
        "SPY/QQQ daily from this repo's pinned 20-year snapshots (offline, reproducible) · $100k "
        "capital · gross target $100k, cap 2× · entry z 2.0 / exit 0.5 / stop 4.0 · warm-up 60 · "
        "commission 1bp + half-spread 2bp + slippage 2bp per side · borrow 25bp/yr · "
        "next-open fills. ")
