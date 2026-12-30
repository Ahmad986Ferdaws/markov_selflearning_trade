"""docs/16's methodology note states the k grid the code really defaults to.

Section 6 said the grid that was run is narrower than "`evaluate()`'s
function-signature default of `{0.3,0.5,0.75}`". #1094 made the function
default the EVAL_GRID_K default, (0.2, 0.35, 0.5, 0.75), and did not touch the
note. The three places that name the grid must agree, and the note must name
that grid rather than the old default as the current one.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import app
from app.cli.evaluate import _parse_floats
from app.config import Settings
from app.services.evaluation import evaluate
from scripts import robustness_study

ROOT = Path(app.__file__).resolve().parent.parent
DOC = (ROOT / "docs" / "16-robustness-study.md").read_text(encoding="utf-8")
GRID = (0.2, 0.35, 0.5, 0.75)


def _note() -> str:
    notes = [line for line in DOC.splitlines() if line.startswith("- **Methodology note:**")]
    assert len(notes) == 1
    return notes[0]


def test_the_function_default_the_setting_and_the_study_use_one_grid():
    assert inspect.signature(evaluate).parameters["grid_k"].default == GRID
    assert _parse_floats(Settings(_env_file=None).eval_grid_k) == GRID
    assert robustness_study.GRID_K == GRID


def test_the_note_names_that_grid_and_no_longer_calls_the_old_one_the_default():
    assert "function-signature default of `{0.3,0.5,0.75}`" not in DOC
    note = _note()
    assert "0.2,0.35,0.5,0.75" in note
    assert "`EVAL_GRID_K` default" in note
    assert "`evaluate()`'s own default" in note
