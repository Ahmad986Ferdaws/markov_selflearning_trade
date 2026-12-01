"""The Makefile, its own `make help`, and the Make targets block of
docs/STATUS.md must name the same targets. A target that exists but is not
listed is one a reader never finds; a listed target that does not exist is a
command that fails. The Makefile is only read as text here: several targets
(`robust`, `long`, `eval`) rewrite committed records under results/ when run,
so nothing is ever executed.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")
STATUS = (ROOT / "docs" / "STATUS.md").read_text(encoding="utf-8")


def _phony_targets() -> set[str]:
    match = re.search(r"^\.PHONY:[ \t]*(.+)$", MAKEFILE, flags=re.MULTILINE)
    assert match, "the Makefile has no .PHONY line"
    names = match.group(1).split()
    assert len(names) == len(set(names)), f"duplicate names on the .PHONY line: {names}"
    return set(names)


def _rule_targets() -> set[str]:
    """Every `name:` rule header: unindented, and not a `NAME := value` assignment."""
    return set(re.findall(r"^([A-Za-z][\w-]*):(?!=)", MAKEFILE, flags=re.MULTILINE))


def _help_recipe() -> str:
    """The tab-indented recipe lines that follow the `help:` rule header."""
    match = re.search(r"^help:[^\n]*\n((?:\t[^\n]*\n)+)", MAKEFILE, flags=re.MULTILINE)
    assert match, "the Makefile has no help: rule with a recipe"
    return match.group(1)


def _mentions(text: str, target: str) -> bool:
    """`make <target>` as a whole word, so `make clean` would not match `make clean-media`."""
    return re.search(rf"\bmake {re.escape(target)}(?![\w-])", text) is not None


def test_the_parsers_see_the_targets_this_file_is_about():
    phony = _phony_targets()
    assert {"help", "test", "diagnose", "rederive", "long", "clean-media"} <= phony
    assert "PY" not in _rule_targets()          # `PY := ...` is an assignment, not a rule
    assert _mentions("  make long     run", "long")
    assert not _mentions("  make long-history", "long")


def test_every_rule_is_declared_phony_and_every_phony_name_has_a_rule():
    assert _rule_targets() == _phony_targets()


def test_make_help_lists_every_target_but_itself():
    recipe = _help_recipe()
    missing = sorted(t for t in _phony_targets() - {"help"} if not _mentions(recipe, t))
    assert missing == [], f"`make help` does not list: {missing}"


def test_status_doc_lists_every_target_but_help():
    missing = sorted(t for t in _phony_targets() - {"help"} if not _mentions(STATUS, t))
    assert missing == [], f"docs/STATUS.md does not list: {missing}"


def test_the_three_study_targets_run_the_commands_they_are_named_for():
    for target, command in (
        ("diagnose", "@$(PY) -m app.cli.diagnose"),
        ("rederive", "@$(PY) scripts/independent_rederivation.py"),
        ("long", "@$(PY) scripts/long_history_study.py"),
    ):
        assert f"\n{target}:\n\t{command}\n" in MAKEFILE, target
