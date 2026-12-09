"""Every test named in docs/20's mandatory-test table still exists.

The 'Mandatory-test mapping (16/16)' table is the doc's claim that each of the
16 spec criteria is enforced by a named test. A rename or deletion of one of
those tests would leave the table pointing at nothing, silently.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
DOC = ROOT / "docs" / "20-kalman-pairs.md"

ROW = re.compile(r"^\|\s*(\d+)\s*\|[^|]*\|([^|]*)\|\s*$")
TEST_NAME = re.compile(r"`(test_[a-z0-9_]+)`")


def _mapping_rows() -> list[tuple[int, str]]:
    text = DOC.read_text(encoding="utf-8")
    heading = "## Mandatory-test mapping (16/16)"
    assert heading in text, f"{DOC.name} lost the heading {heading!r}"
    section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        match = ROW.match(line.strip())
        if match:
            rows.append((int(match.group(1)), match.group(2)))
    return rows


def _defined_test_names() -> set[str]:
    names: set[str] = set()
    for path in (ROOT / "tests").glob("*.py"):
        names.update(re.findall(r"^\s*(?:async\s+)?def (test_[a-z0-9_]+)\(", path.read_text(encoding="utf-8"),
                                re.MULTILINE))
    return names


def test_mapping_table_has_rows_one_to_sixteen():
    assert [number for number, _ in _mapping_rows()] == list(range(1, 17))


def test_rows_one_to_fifteen_each_name_a_test():
    # Row 16 ("Passing != profitability") is enforced by the absence of a test.
    unnamed = [number for number, cell in _mapping_rows() if number != 16 and not TEST_NAME.search(cell)]
    assert unnamed == []


def test_every_test_named_in_the_mapping_is_defined():
    named = [name for _, cell in _mapping_rows() for name in TEST_NAME.findall(cell)]
    defined = _defined_test_names()
    missing = sorted(name for name in named if name not in defined)
    assert missing == [], f"docs/20 names tests that no tests/*.py defines: {missing}"
