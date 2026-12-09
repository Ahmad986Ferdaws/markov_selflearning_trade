"""The site's CSP allows its one inline script by hash, not by 'unsafe-inline'.

design/index.html runs all of its own code from a single inline ``<script>`` block.
design/vercel.json's ``script-src`` names that block's sha256, so an injected inline
script would be refused. These pin, with regexes and no HTML parser:

  1. the page has exactly one ``<script>`` without a src attribute;
  2. that block's sha256, in CSP source form, is one of the script-src sources;
  3. script-src no longer carries 'unsafe-inline';
  4. the page has no inline event-handler attribute and no ``javascript:`` URL,
     which a hash does not allow.

Any edit to the inline script changes the hash; design/README.md says how to
recompute it. style-src keeps 'unsafe-inline' and is not checked here.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"
VERCEL = ROOT / "design" / "vercel.json"


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _script_src() -> list[str]:
    """The sources of script-src in the site-wide Content-Security-Policy."""
    config = json.loads(VERCEL.read_text(encoding="utf-8"))
    headers = [h for rule in config["headers"] if rule["source"] == "/(.*)" for h in rule["headers"]]
    value = next(h["value"] for h in headers if h["key"] == "Content-Security-Policy")
    for directive in value.split(";"):
        parts = directive.split()
        if parts and parts[0] == "script-src":
            return parts[1:]
    raise AssertionError("the CSP has no script-src directive")


def _inline_scripts() -> list[str]:
    return re.findall(r"<script>(.*?)</script>", _page(), re.DOTALL)


def _csp_hash(text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return "'sha256-" + base64.b64encode(digest).decode("ascii") + "'"


def test_the_page_has_exactly_one_script_without_a_src():
    tags = re.findall(r"<script\b([^>]*)>", _page(), re.IGNORECASE)
    assert len([attrs for attrs in tags if "src=" not in attrs]) == 1
    assert len(_inline_scripts()) == 1


def test_script_src_allows_the_inline_script_by_its_sha256():
    (script,) = _inline_scripts()
    expected = _csp_hash(script)
    assert expected in _script_src(), (
        f"design/vercel.json script-src must list {expected} for the current inline script"
    )


def test_script_src_does_not_allow_unsafe_inline():
    assert "'unsafe-inline'" not in _script_src()


def test_the_page_has_no_inline_event_handler_attribute():
    assert not re.findall(r'\son[a-z]+="', _page())


def test_the_page_has_no_javascript_url():
    """No attribute value starts with javascript: (a CSS comment saying 'no JavaScript:' is fine)."""
    assert not re.findall(r"""=\s*["']?\s*javascript:""", _page(), re.IGNORECASE)
