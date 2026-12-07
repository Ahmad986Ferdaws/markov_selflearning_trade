"""The results table on the site keeps its row headers and a full row of cells.

design/index.html prints the policy results as a six-column table. Two things
make it readable without sight and are easy to lose in an edit:

  1. the first cell of every body row is a row header (``<th scope="row">``), so
     a screen reader announces "Buy & hold, Sharpe, -1.17" rather than a bare
     number;
  2. no cell is aria-hidden. Hiding a ``<td>`` removes the cell itself from the
     accessibility tree, which left the pending LLM-agent row with two cells
     under six column headers. The dash is hidden on an inner ``<span>`` instead
     and each value cell says "not yet run".

Regexes only; no HTML parser.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"

COLUMNS = 6


def _table() -> str:
    """The markup of the single results table."""
    tables = re.findall(r'<table class="rtable\b[^>]*>.*?</table>', INDEX.read_text(encoding="utf-8"), re.DOTALL)
    assert len(tables) == 1, f"expected exactly one results table, found {len(tables)}"
    return tables[0]


def _rows(section: str) -> list[str]:
    """Each ``<tr>...</tr>`` inside the table's <thead> or <tbody>, in order."""
    block = re.search(rf"<{section}>(.*?)</{section}>", _table(), re.DOTALL)
    assert block is not None, f"the results table has no <{section}>"
    return re.findall(r"<tr\b[^>]*>.*?</tr>", block.group(1), re.DOTALL)


def _cells(row: str) -> list[str]:
    """The opening tag of every cell in a row."""
    return re.findall(r"<t[dh]\b[^>]*>", row)


def test_the_table_has_three_body_rows_under_one_header_row():
    assert len(_rows("thead")) == 1
    assert len(_rows("tbody")) == 3


def test_no_table_cell_is_hidden_from_the_accessibility_tree():
    hidden = [tag for tag in re.findall(r"<t[dh]\b[^>]*>", _table()) if "aria-hidden" in tag]
    assert not hidden, f"aria-hidden on a cell removes the cell itself: {hidden}"


def test_every_body_row_starts_with_a_row_header():
    for row in _rows("tbody"):
        first = _cells(row)[0]
        assert first == '<th scope="row">', f"row does not start with a row header: {row[:60]!r}"


def test_only_the_first_cell_of_a_body_row_is_a_header():
    for row in _rows("tbody"):
        assert not [tag for tag in _cells(row)[1:] if tag.startswith("<th")], row[:60]


def test_every_row_has_one_cell_per_column():
    for row in _rows("thead") + _rows("tbody"):
        assert len(_cells(row)) == COLUMNS, f"{len(_cells(row))} cells, expected {COLUMNS}: {row[:60]!r}"


def test_the_pending_row_says_not_yet_run_in_each_of_its_five_value_cells():
    pending = [row for row in _rows("tbody") if 'class="pend"' in row]
    assert len(pending) == 1
    row = pending[0]
    assert row.count("not yet run") == COLUMNS - 1
    cell = '<td><span aria-hidden="true">—</span><span class="vh">not yet run</span></td>'
    assert row.count(cell) == COLUMNS - 1
