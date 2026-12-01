"""The site's img-src allows the page's own origin and nothing else.

design/index.html has no <img>, no CSS url() and no data: URI; its only image is
the same-origin design/favicon.svg, and the canvases and the WebGL scene load no
texture. So the CSP in design/vercel.json can say ``img-src 'self'`` with no
``data:`` source. These pin both halves: the directive is exactly 'self', and
the page and the favicon still need nothing wider (embed a data: image or a CSS
url() and this file fails, which is the point). Regexes only; no HTML parser.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
DESIGN = ROOT / "design"


def _csp() -> dict[str, list[str]]:
    """The site-wide Content-Security-Policy from vercel.json as {directive: [sources]}."""
    config = json.loads((DESIGN / "vercel.json").read_text(encoding="utf-8"))
    headers = [h for rule in config["headers"] if rule["source"] == "/(.*)" for h in rule["headers"]]
    value = next(h["value"] for h in headers if h["key"] == "Content-Security-Policy")
    policy: dict[str, list[str]] = {}
    for directive in value.split(";"):
        parts = directive.split()
        if parts:
            policy[parts[0]] = parts[1:]
    return policy


def test_img_src_allows_only_the_sites_own_origin():
    assert _csp()["img-src"] == ["'self'"]


@pytest.mark.parametrize("name", ["index.html", "favicon.svg"])
@pytest.mark.parametrize("needle", ["data:", "url("])
def test_the_page_and_the_favicon_need_nothing_wider_than_self(name, needle):
    text = (DESIGN / name).read_text(encoding="utf-8")
    assert needle not in text, f"design/{name} contains {needle!r}: img-src 'self' may now be too narrow"
