"""The Markov scene does not follow the pointer when the visitor asked for no motion.

design/index.html's Three.js scene freezes its own rotation and its particles
under ``prefers-reduced-motion: reduce`` (``theta+=RM?0:...``), but the frame
loop also turns the whole graph by ``camTarget``, which the canvas's pointermove
and pointerleave handlers tween. Those two listeners must only be registered
when motion is allowed, so ``camTarget`` stays at {x:0, y:0} and moving the
mouse over the canvas rotates nothing. Regexes only on the inline script; the
default (motion allowed) behaviour is not touched.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

_SCENE_1 = re.compile(r"/\* -{10} SCENE 1:.*?(?=/\* -{10} SCENE 2:)", re.DOTALL)
# One statement that registers a pointer listener on the scene's canvas, with whatever
# precedes it on the same statement (back to the previous ';', '{' or '}').
_LISTENER = r"([^;{{}}]*)\bcanvas\.addEventListener\('{event}'"


def _page() -> str:
    return INDEX.read_text(encoding="utf-8")


def _scene_1() -> str:
    """The '/* ---------- SCENE 1' block of the inline script, up to SCENE 2."""
    blocks = _SCENE_1.findall(_page())
    assert len(blocks) == 1, f"expected exactly one SCENE 1 block, found {len(blocks)}"
    return blocks[0]


def test_the_reduced_motion_flag_is_declared_exactly_once():
    assert _page().count("const RM = matchMedia('(prefers-reduced-motion: reduce)')") == 1


@pytest.mark.parametrize("event", ["pointermove", "pointerleave"])
def test_the_scene_registers_its_pointer_listener_only_when_motion_is_allowed(event):
    statements = re.findall(_LISTENER.format(event=event), _scene_1())
    assert len(statements) == 1, f"expected one canvas {event} listener in SCENE 1, found {len(statements)}"
    assert re.fullmatch(r"\s*if\(!RM\)\s*", statements[0]), (
        f"the {event} listener is not guarded by if(!RM): {statements[0]!r}"
    )


def test_both_guards_come_before_the_label_projection_in_the_scene():
    setup = _scene_1().split("const v=new THREE.Vector3()")[0]
    assert len(re.findall(r"if\(!RM\)\s*canvas\.addEventListener\('pointer(?:move|leave)'", setup)) == 2


def test_the_frame_loop_still_freezes_rotation_and_particles_under_reduced_motion():
    scene = _scene_1()
    assert "theta+=RM?0:" in scene
    assert "pt.t+=RM?0:pt.sp" in scene


def test_the_pointer_target_starts_at_rest():
    assert "const camTarget={x:0,y:0};" in _scene_1()
