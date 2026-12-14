"""The site's hero eyebrow names what the page measures: the Markov regime model.

design/index.html's hero used to open with "Autonomous trading agent". No agent has
produced a number on the page: the results table's LLM-agent row still reads
"not yet run", and README.md says the project is not a profit bot. The eyebrow must
not claim an agent while that row is pending. Regexes only.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_HERO = re.compile(r'<section class="hero">(.*?)</section>', re.DOTALL)
_EYEBROW = re.compile(r'<span class="eyebrow">(.*?)</span>', re.DOTALL)
_AGENT_ROW = re.compile(r'<tr class="pend"><th scope="row">LLM agent\b(.*?)</tr>', re.DOTALL)


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _hero_eyebrows() -> list[str]:
    heroes = _HERO.findall(_page())
    assert len(heroes) == 1, f"expected exactly one hero section, found {len(heroes)}"
    return _EYEBROW.findall(heroes[0])


def test_the_hero_has_exactly_one_eyebrow():
    assert len(_hero_eyebrows()) == 1


def test_the_hero_eyebrow_does_not_claim_an_agent():
    (eyebrow,) = _hero_eyebrows()
    assert not re.search(r"agent|autonomous", eyebrow, re.IGNORECASE), eyebrow


def test_the_llm_agent_row_is_still_not_yet_run():
    rows = _AGENT_ROW.findall(_page())
    assert len(rows) == 1, f"expected one pending LLM-agent row, found {len(rows)}"
    assert '<span class="vh">not yet run</span>' in rows[0]
