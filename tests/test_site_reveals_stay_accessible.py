"""The site's scroll reveals fade content in with opacity, never with visibility.

GSAP's ``autoAlpha:0`` is ``opacity:0`` plus ``visibility:hidden``. design/index.html
renders the from-state of every ``.rv`` reveal (section headings, the verdict, the
anatomy rows, the chart, the results table, the quote), the disclosure cards and the
tie band immediately, so ``autoAlpha`` would take all of them out of the accessibility
tree and find-in-page until the reader scrolls each one near the viewport. Plain
``opacity`` animates the same way and keeps the nodes exposed. Regexes only.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_REVEALED = (".rv", ".cav", ".tieband", ".stamp")


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _inline_script() -> str:
    """The single <script> block without a src attribute."""
    blocks = re.findall(r"<script>(.*?)</script>", _page(), re.DOTALL)
    assert len(blocks) == 1, f"expected exactly one inline <script>, found {len(blocks)}"
    return blocks[0]


def _stylesheet() -> str:
    """The main stylesheet, ignoring the <noscript> fallback sheet in the head."""
    page = re.sub(r"<noscript>.*?</noscript>", "", _page(), flags=re.DOTALL)
    blocks = re.findall(r"<style>(.*?)</style>", page, re.DOTALL)
    assert len(blocks) == 1, f"expected exactly one <style> block, found {len(blocks)}"
    return blocks[0]


def test_the_inline_script_never_uses_autoalpha():
    assert "autoAlpha" not in _inline_script()


def test_the_reveals_still_animate_opacity():
    script = _inline_script()
    assert "gsap.fromTo(el,{opacity:0,y:26}" in script
    assert "gsap.from('.cav .c',{y:24,opacity:0" in script
    assert "gsap.set('.tieband .big,.tieband .eqv,.stamp',{opacity:0})" in script


@pytest.mark.parametrize("selector", _REVEALED)
def test_the_stylesheet_never_hides_a_revealed_block_with_visibility(selector):
    for rule_selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", _stylesheet()):
        if not re.search(r"visibility\s*:\s*hidden", body):
            continue
        for sel in rule_selectors.split(","):
            assert not re.search(re.escape(selector) + r"(?![\w-])", sel), (
                f"{sel.strip()!r} sets visibility:hidden on {selector}"
            )
