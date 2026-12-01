"""The site's response headers keep refusing what they refuse today.

tests/test_site_assets.py pins which hosts the Content-Security-Policy in
design/vercel.json *allows*. Nothing pinned the headers that say no: delete
X-Frame-Options or ``object-src 'none'`` and the suite stayed green. These pin,
for the site-wide ``/(.*)`` rule:

  1. the four plain security headers (nosniff, no framing, a strict referrer,
     a Permissions-Policy that switches four device features off);
  2. the CSP's deny-by-default directives and its one font host;
  3. that no directive anywhere carries a wildcard, plain http: or 'unsafe-eval';
  4. caching: the favicon may be cached for a week, the HTML must not get a
     Cache-Control at all (it has to be revalidated).

script-src and img-src are deliberately not pinned to an exact list here; other
tests own those. No production file is read except design/vercel.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
VERCEL = ROOT / "design" / "vercel.json"

SITE_WIDE = "/(.*)"


def _rules() -> list[dict]:
    return json.loads(VERCEL.read_text(encoding="utf-8"))["headers"]


def _headers(source: str) -> dict[str, str]:
    """The headers of the single rule whose source is exactly ``source``."""
    rules = [rule for rule in _rules() if rule["source"] == source]
    assert len(rules) == 1, f"expected exactly one {source!r} rule, found {len(rules)}"
    keys = [h["key"] for h in rules[0]["headers"]]
    assert len(keys) == len(set(keys)), f"{source!r} sets a header twice: {keys}"
    return {h["key"]: h["value"] for h in rules[0]["headers"]}


def _csp() -> dict[str, list[str]]:
    """The site-wide Content-Security-Policy as {directive: [sources]}."""
    policy: dict[str, list[str]] = {}
    for directive in _headers(SITE_WIDE)["Content-Security-Policy"].split(";"):
        parts = directive.split()
        if parts:
            assert parts[0] not in policy, f"directive {parts[0]!r} appears twice; a browser ignores the second"
            policy[parts[0]] = parts[1:]
    return policy


# --- 1. Plain security headers -----------------------------------------------------------
@pytest.mark.parametrize(
    "key, value",
    [
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ],
)
def test_the_site_wide_rule_sets_the_plain_security_header(key, value):
    assert _headers(SITE_WIDE)[key] == value


@pytest.mark.parametrize("feature", ["geolocation", "microphone", "camera", "payment"])
def test_permissions_policy_switches_the_device_feature_off(feature):
    entries = [entry.strip() for entry in _headers(SITE_WIDE)["Permissions-Policy"].split(",")]
    assert f"{feature}=()" in entries


# --- 2. CSP: deny by default ---------------------------------------------------------------
def test_default_src_is_the_sites_own_origin_only():
    assert _csp()["default-src"] == ["'self'"]


@pytest.mark.parametrize("directive", ["connect-src", "frame-ancestors", "base-uri", "form-action", "object-src"])
def test_the_csp_directive_allows_nothing(directive):
    assert _csp()[directive] == ["'none'"]


def test_the_csp_upgrades_insecure_requests():
    assert _csp()["upgrade-insecure-requests"] == []


def test_fonts_come_from_the_one_font_host():
    assert _csp()["font-src"] == ["https://fonts.gstatic.com"]


# --- 3. CSP: nothing wide open -------------------------------------------------------------
@pytest.mark.parametrize("needle", ["*", "http:", "'unsafe-eval'"])
def test_no_csp_directive_contains_a_wildcard_plain_http_or_unsafe_eval(needle):
    offenders = {name: sources for name, sources in _csp().items() if any(needle in s for s in sources)}
    assert not offenders, f"{needle!r} in {offenders}"


# --- 4. Caching ----------------------------------------------------------------------------
def test_the_favicon_may_be_cached_for_a_week():
    assert _headers("/favicon.svg")["Cache-Control"] == "public, max-age=604800"


def test_the_html_gets_no_cache_control_so_it_is_revalidated():
    assert "Cache-Control" not in _headers(SITE_WIDE)
