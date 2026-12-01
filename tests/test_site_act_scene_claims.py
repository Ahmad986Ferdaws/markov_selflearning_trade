"""The site's Act scene names only guards the engine behind its numbers has.

The ledger canvas in the method section of design/index.html used to print
``guards: 20% cap · liq floor · no shorts``. The results the page reports come
from the daily engine in app/services/evaluation.py, which takes a target
exposure in [0, 1] and applies the cost model: it has no allocation cap and no
liquidity floor, and it never imports app/services/guards.py (those guards
belong to the quarantined legacy intraday path, where guards.py itself notes the
floor "has never fired"). These pin the caption to a claim that is true of that
engine, and pin the reason. Plain substring checks only.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest

import app
from app.services import evaluation

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

CAPTION = "long / flat only · no shorts · no leverage"


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


@pytest.mark.parametrize("claim", ["20% cap", "liq floor"])
def test_the_page_no_longer_claims_a_guard_the_daily_engine_lacks(claim):
    assert claim not in _page()


def test_the_ledger_caption_is_drawn_once_at_the_old_position():
    assert _page().count(f"ctx.fillText('{CAPTION}', pad, H-34);") == 1


@pytest.mark.parametrize("name", ["guards", "max_allocation_pct", "liquidity_floor"])
def test_the_daily_engine_does_not_reference_the_legacy_guards(name):
    assert name not in inspect.getsource(evaluation)

