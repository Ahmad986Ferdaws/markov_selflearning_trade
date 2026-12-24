"""CI never cancels a run on main; only pull-request runs are superseded.

Every push to main shares one concurrency group, so with a literal
``cancel-in-progress: true`` each merge cancelled the run of the merge before it
and a batch of merges left only its last commit with a finished result. The
workflow is read as text (no YAML parser), like tests/test_ci_workflow_contract.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _workflow_lines() -> list[str]:
    """The workflow without blank lines and without comment-only lines."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return [line.rstrip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _concurrency_block() -> dict[str, str]:
    lines = _workflow_lines()
    assert lines.count("concurrency:") == 1, "expected exactly one top-level concurrency: block"
    block = {}
    for line in lines[lines.index("concurrency:") + 1 :]:
        if not line.startswith(" "):
            break
        key, _, value = line.strip().partition(":")
        block[key] = value.strip()
    return block


def test_the_workflow_has_one_concurrency_block_grouped_by_ref():
    block = _concurrency_block()

    assert set(block) == {"group", "cancel-in-progress"}
    assert "github.ref" in block["group"]
    assert "github.workflow" in block["group"]


def test_cancel_in_progress_is_an_expression_that_spares_main():
    value = _concurrency_block()["cancel-in-progress"]

    assert value not in {"true", "false"}, "a literal value treats main like any pull-request branch"
    expression = re.fullmatch(r"\$\{\{\s*(.+?)\s*\}\}", value)
    assert expression, f"cancel-in-progress is not a single expression: {value!r}"
    assert re.fullmatch(r"github\.ref\s*!=\s*'refs/heads/main'", expression.group(1)), value



def test_each_run_on_main_gets_a_concurrency_group_of_its_own():
    # In one shared group a pending main run is cancelled by the next merge even
    # when cancel-in-progress is off; a per-run group cannot be superseded.
    group = _concurrency_block()["group"]

    assert re.search(
        r"github\.ref\s*==\s*'refs/heads/main'\s*&&\s*github\.run_id\s*\|\|\s*github\.ref\b", group
    ), group
