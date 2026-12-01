"""The site's page outline and its in-page links hold together.

tests/test_site_assets.py checks that every local file the page references
exists, but it deliberately skips ``#fragment`` links, so renaming a section id
would silently break the nav, the skip link and both hero buttons. These pin the
skeleton of design/index.html that a reader, a keyboard and a screen reader all
lean on:

  1. headings: exactly one <h1>, and no level is skipped on the way down;
  2. in-page links: every ``href="#x"`` names an id that exists exactly once;
  3. landmarks: one <main>, the skip link is the first link in <body> and
     targets it, and every <nav> has its own non-empty label;
  4. decoration: every <canvas> is hidden from assistive technology, either
     itself or by the ``#stage`` wrapper around it;
  5. the results table has a caption and column headers, and the equity chart
     is an image with a text alternative.

Regexes only, no HTML parser; scripts, styles and comments are dropped first so
markup inside a template string cannot be mistaken for the page's own.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_ATTR = re.compile(r'([a-zA-Z-]+)\s*=\s*"([^"]*)"')


def _markup() -> str:
    """The page with comments, <script> and <style> blocks removed."""
    page = INDEX.read_text(encoding="utf-8")
    page = re.sub(r"<!--.*?-->", "", page, flags=re.DOTALL)
    page = re.sub(r"<script\b[^>]*>.*?</script>", "", page, flags=re.DOTALL)
    return re.sub(r"<style\b[^>]*>.*?</style>", "", page, flags=re.DOTALL)


def _body() -> str:
    return _markup().split("<body", 1)[1]


def _open_tags(name: str, markup: str | None = None) -> list[dict[str, str]]:
    """Attribute dicts (lower-cased names) of every ``<name ...>`` opening tag, in order."""
    found = re.findall(rf"<{name}\b([^>]*)>", _markup() if markup is None else markup)
    return [{key.lower(): value for key, value in _ATTR.findall(attrs)} for attrs in found]


def _ids() -> list[str]:
    return re.findall(r'<[a-zA-Z][^>]*?\sid="([^"]*)"', _markup())


def _div_span(open_tag: str) -> tuple[int, int]:
    """(start, end) offsets in the markup of the <div> that opens with ``open_tag``."""
    markup = _markup()
    assert markup.count(open_tag) == 1, f"expected exactly one {open_tag!r}"
    start = markup.index(open_tag)
    depth = 0
    for match in re.finditer(r"<div\b|</div>", markup[start:]):
        depth += 1 if match.group() != "</div>" else -1
        if depth == 0:
            return start, start + match.end()
    raise AssertionError(f"{open_tag!r} is never closed")


# --- 1. Headings -------------------------------------------------------------------------
def _heading_levels() -> list[int]:
    return [int(level) for level in re.findall(r"<h([1-6])\b", _markup())]


def test_the_page_has_exactly_one_h1_and_it_comes_first():
    levels = _heading_levels()
    assert levels.count(1) == 1
    assert levels[0] == 1


def test_no_heading_level_is_skipped_on_the_way_down():
    levels = _heading_levels()
    assert len(levels) >= 5, f"the page lost its headings? {levels}"
    jumps = [(a, b) for a, b in zip(levels, levels[1:]) if b - a > 1]
    assert not jumps, f"heading levels {levels} skip a level at {jumps}"


# --- 2. In-page links --------------------------------------------------------------------
def test_no_id_is_declared_twice():
    ids = _ids()
    assert sorted(ids) == sorted(set(ids)), f"duplicate ids: {sorted(i for i in set(ids) if ids.count(i) > 1)}"


def test_every_in_page_link_names_an_id_that_exists_exactly_once():
    ids = _ids()
    fragments = sorted({href[1:] for href in re.findall(r'href="(#[^"]*)"', _markup())})
    assert len(fragments) >= 5, f"the page lost its in-page links? {fragments}"
    dangling = [f"#{name}" for name in fragments if ids.count(name) != 1]
    assert not dangling, f"in-page links with no single target: {dangling}"


# --- 3. Landmarks ------------------------------------------------------------------------
def test_there_is_exactly_one_main_and_it_has_an_id():
    mains = _open_tags("main")
    assert len(mains) == 1
    assert mains[0].get("id")
    assert _markup().count("</main>") == 1


def test_the_skip_link_is_the_first_link_in_the_body_and_targets_main():
    first = _open_tags("a", _body())[0]
    assert first.get("class") == "skip"
    assert first.get("href") == "#" + _open_tags("main")[0]["id"]


def test_every_nav_has_its_own_non_empty_label():
    labels = [nav.get("aria-label", "").strip() for nav in _open_tags("nav")]
    assert labels == ["Site", "Footer"]
    assert all(labels) and len(set(labels)) == len(labels)


# --- 4. Decorative canvases --------------------------------------------------------------
def test_every_canvas_is_hidden_itself_or_by_the_stage_wrapper():
    markup = _markup()
    stage_open = re.findall(r'<div\b[^>]*\bid="stage"[^>]*>', markup)
    assert len(stage_open) == 1 and 'aria-hidden="true"' in stage_open[0], stage_open
    start, end = _div_span(stage_open[0])
    canvases = list(re.finditer(r"<canvas\b([^>]*)>", markup))
    assert len(canvases) >= 4, f"the page lost its canvases? found {len(canvases)}"
    exposed = [
        m.group(0) for m in canvases
        if 'aria-hidden="true"' not in m.group(1) and not start < m.start() < end
    ]
    assert not exposed, f"canvases a screen reader would meet: {exposed}"


# --- 5. Table and chart ------------------------------------------------------------------
def test_the_results_table_has_a_caption_and_column_scoped_headers():
    tables = re.findall(r"<table\b[^>]*>.*?</table>", _markup(), re.DOTALL)
    assert len(tables) == 1
    caption = re.search(r"<caption\b[^>]*>([^<]+)</caption>", tables[0])
    assert caption is not None and caption.group(1).strip()
    thead = re.search(r"<thead>(.*?)</thead>", tables[0], re.DOTALL)
    assert thead is not None
    headers = _open_tags("th", thead.group(1))
    assert len(headers) >= 2
    assert all(th.get("scope") == "col" for th in headers), headers


def test_the_equity_chart_is_an_image_with_a_text_alternative():
    charts = [svg for svg in _open_tags("svg") if svg.get("id") == "equity"]
    assert len(charts) == 1
    assert charts[0].get("role") == "img"
    assert charts[0].get("aria-label", "").strip()
