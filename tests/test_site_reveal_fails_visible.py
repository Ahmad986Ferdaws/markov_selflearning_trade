"""The scroll-reveal sections stay readable when the inline script never runs.

``nogsap`` is added by the inline script itself and ``<noscript>`` only applies when
JavaScript is off, so neither fallback helps when the script is blocked (a stale CSP
hash) or throws before the reveals are wired. The stylesheet therefore must not hide
``.rv`` on its own: the script sets the hidden start state with ``gsap.fromTo``.
Regexes only.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_RULE = re.compile(r"([^{}]+)\{([^{}]*)\}")
_REVEAL_FROM_STATE = "gsap.fromTo(el,{opacity:0,y:26}"


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _stylesheet() -> str:
    """The main stylesheet without the <noscript> fallback sheet and without comments."""
    page = re.sub(r"<noscript>.*?</noscript>", "", _page(), flags=re.DOTALL)
    blocks = re.findall(r"<style>(.*?)</style>", page, re.DOTALL)
    assert len(blocks) == 1, f"expected exactly one <style> block, found {len(blocks)}"
    return re.sub(r"/\*.*?\*/", "", blocks[0], flags=re.DOTALL)


def _bare_rv_declarations() -> list[dict[str, str]]:
    """Declarations of every rule whose selector list contains exactly ``.rv``."""
    found = []
    for selectors, body in _RULE.findall(_stylesheet()):
        if ".rv" not in [selector.strip() for selector in selectors.split(",")]:
            continue
        declarations = {}
        for declaration in body.split(";"):
            if ":" in declaration:
                name, value = declaration.split(":", 1)
                declarations[name.strip().lower()] = value.replace("!important", "").strip().lower()
        found.append(declarations)
    return found


def test_the_stylesheet_still_has_a_bare_rv_rule():
    assert _bare_rv_declarations(), "no rule targets .rv on its own; the parser or the page changed"


def test_no_bare_rv_rule_hides_the_element():
    for declarations in _bare_rv_declarations():
        opacity = declarations.get("opacity")
        assert opacity is None or float(opacity) != 0, f".rv is hidden by CSS alone: {declarations}"


def test_no_bare_rv_rule_moves_the_element():
    for declarations in _bare_rv_declarations():
        assert declarations.get("transform", "none") == "none", f".rv is offset by CSS alone: {declarations}"


def test_the_script_still_sets_the_hidden_start_state_of_the_reveal():
    scripts = re.findall(r"<script>(.*?)</script>", _page(), re.DOTALL)
    assert len(scripts) == 1
    assert _REVEAL_FROM_STATE in scripts[0]
