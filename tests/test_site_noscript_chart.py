"""With JavaScript off, the empty chart and its scrub hint are hidden.

design/index.html ships ``<svg id="equity">`` with no children: every path, axis
and the arrow-key handler are created by the inline script, and ``#scrub`` holds
a static "hover, drag, or press" hint. Without scripts that left a blank,
focusable box and an instruction that does nothing. The ``<noscript>`` stylesheet
now hides both; the legend above them, which states both results, stays visible.
Regexes only, like tests/test_site_noscript_fallback.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_NOSCRIPT = re.compile(r"<noscript>(.*?)</noscript>", re.DOTALL)
_EQUITY = re.compile(r'<svg\b[^>]*\bid="equity"[^>]*>(.*?)</svg>', re.DOTALL)
_SCRUB = re.compile(r'<div\b[^>]*\bid="scrub"[^>]*>.*?</div>', re.DOTALL)
_LEGEND = re.compile(r'<div class="legend">.*?</div>', re.DOTALL)


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _noscript_rules() -> str:
    """The no-JS stylesheet with its comments removed, so only rules are matched."""
    blocks = _NOSCRIPT.findall(_page())
    assert len(blocks) == 1, f"expected exactly one <noscript> block, found {len(blocks)}"
    return re.sub(r"/\*.*?\*/", "", blocks[0], flags=re.DOTALL)


def _hidden_selectors() -> set[str]:
    """Every selector of a no-JS rule whose declarations include ``display:none``."""
    selectors: set[str] = set()
    for group, body in re.findall(r"([^{}]+)\{([^{}]*)\}", _noscript_rules()):
        if re.search(r"display\s*:\s*none", body):
            selectors.update(part.strip() for part in group.split(","))
    return selectors


def test_the_static_chart_svg_ships_with_no_child_markup():
    svgs = _EQUITY.findall(_page())

    assert len(svgs) == 1, "expected exactly one <svg id=\"equity\"> element"
    assert svgs[0].strip() == "", "the chart now ships static markup; the no-JS rule would hide it"


def test_the_noscript_stylesheet_hides_the_chart_and_the_scrub_hint_from_the_root():
    hidden = _hidden_selectors()

    assert "html #equity" in hidden
    assert "html #scrub" in hidden


def test_the_legend_with_both_results_sits_outside_the_hidden_elements():
    page = _page()
    legends = _LEGEND.findall(page)

    assert len(legends) == 1
    assert "−41.1%" in legends[0] and "−47.7%" in legends[0]
    for hidden in (_SCRUB.search(page), _EQUITY.search(page)):
        assert hidden is not None
        assert "legend" not in hidden.group(0)
        assert not hidden.start() <= page.index(legends[0]) < hidden.end()
    assert not {"html .legend", "html .chartwrap", "html .top"} & _hidden_selectors()
