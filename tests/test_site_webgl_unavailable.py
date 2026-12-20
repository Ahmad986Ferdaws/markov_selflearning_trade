"""The 3D scene gives up quietly when the browser cannot create a WebGL context.

three.js throws from ``new THREE.WebGLRenderer(...)`` when no context is available
(WebGL disabled, blocklisted GPU, exhausted contexts). Unguarded, that throw leaves
the single outer IIFE of design/index.html, so nothing after scene 1 runs: no scroll
reveal, no race count-up, no method steps. The constructor must sit in a ``try`` whose
``catch`` returns from the scene's own IIFE, the same way the missing-THREE guard
does. Regexes only.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_SCENE_1 = re.compile(r"/\* -{10} SCENE 1:.*?(?=/\* -{10} SCENE 2:)", re.DOTALL)
_CONSTRUCTOR = "new THREE.WebGLRenderer("
_GUARDED = re.compile(
    r"try\s*\{[^{}]*new THREE\.WebGLRenderer\(\{[^{}]*\}\);?\s*\}\s*catch\s*\(\s*\w+\s*\)\s*\{\s*return;?\s*\}"
)


def _scene_1() -> str:
    """The '/* ---------- SCENE 1' block of the inline script, up to SCENE 2."""
    blocks = _SCENE_1.findall(INDEX.read_text(encoding="utf-8"))
    assert len(blocks) == 1, f"expected exactly one SCENE 1 block, found {len(blocks)}"
    return blocks[0]


def test_scene_1_creates_exactly_one_webgl_renderer():
    assert _scene_1().count(_CONSTRUCTOR) == 1


def test_the_page_creates_no_webgl_renderer_outside_scene_1():
    assert INDEX.read_text(encoding="utf-8").count(_CONSTRUCTOR) == 1


def test_the_renderer_is_created_inside_a_try_whose_catch_returns():
    guarded = _GUARDED.findall(_scene_1())
    assert len(guarded) == 1, "new THREE.WebGLRenderer(...) is not wrapped in try{...}catch(e){ return; }"


def test_the_renderer_binding_is_declared_before_the_try_so_the_scene_can_use_it():
    scene = _scene_1()
    declaration, attempt = scene.find("let renderer;"), scene.find("try{")
    assert declaration != -1, "the renderer is no longer declared with `let renderer;`"
    assert declaration < attempt < scene.find(_CONSTRUCTOR)
    assert "renderer.setClearColor(" in scene[scene.find(_CONSTRUCTOR) :]
