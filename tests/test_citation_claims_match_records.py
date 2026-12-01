"""CITATION.cff makes three checkable claims that tests/test_citation_metadata.py
does not tie to anything: the release date, "20 markets", and "16,773 held-out
predictions". A citing paper copies them verbatim, so each is pinned here to
its source: the date to the CHANGELOG heading of the version being cited, the
two numbers to the committed study records. Regexes on the text, like the
metadata test: the suite has no yaml dependency. The records under results/
are only read.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
CITATION = (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def _field(name: str, text: str = CITATION) -> str:
    """A top-level `name:` scalar with surrounding quotes stripped."""
    match = re.search(rf"^{re.escape(name)}:[ \t]*(.+?)[ \t]*$", text, flags=re.MULTILINE)
    assert match, f"CITATION.cff has no top-level '{name}:' field"
    return match.group(1).strip("\"'")


def _abstract(text: str = CITATION) -> str:
    """The folded `abstract: >-` scalar as one line: its indented continuation
    lines joined with single spaces, which is how YAML folds them."""
    match = re.search(r"^abstract:[^\n]*\n((?:[ \t]+[^\n]*\n|[ \t]*\n)+)", text, flags=re.MULTILINE)
    assert match, "CITATION.cff has no folded 'abstract:' block"
    return " ".join(match.group(1).split())


def _claimed_predictions(text: str = CITATION) -> int:
    match = re.search(r"\b([\d,]+) held-out predictions\b", _abstract(text))
    assert match, "the abstract no longer states a held-out prediction count"
    return int(match.group(1).replace(",", ""))


def _claimed_markets(text: str = CITATION) -> int:
    match = re.search(r"\bOn (\d+) markets\b", _abstract(text))
    assert match, "the abstract no longer states a market count"
    return int(match.group(1))


def _record(study: str) -> dict:
    return json.loads((ROOT / "results" / study / "summary.json").read_text(encoding="utf-8"))


def _changelog_date(version: str) -> str:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    match = re.search(
        rf"^## \[{re.escape(version)}\] — (\d{{4}}-\d{{2}}-\d{{2}})\b", changelog, flags=re.MULTILINE
    )
    assert match, f"CHANGELOG.md has no '## [{version}] — <date>' heading"
    return match.group(1)


def test_the_abstract_is_read_across_its_folded_lines():
    abstract = _abstract()
    assert abstract.startswith("A daily walk-forward evaluation harness")
    assert "\n" not in abstract
    # a claim split over two lines of the folded scalar is still found
    folded = "abstract: >-\n  verified pointwise across 16,773\n  held-out predictions.\nversion: 1\n"
    assert _claimed_predictions(folded) == 16773
    assert "version" not in _abstract(folded)


def test_release_date_is_the_changelog_date_of_the_cited_version():
    assert _field("date-released") == _changelog_date(_field("version"))


def test_held_out_prediction_count_equals_the_logic_depth_record():
    assert _claimed_predictions() == _record("logic_depth")["aggregate"]["pooled_predictions"]


def test_held_out_prediction_count_is_the_sum_of_the_two_study_records():
    robustness = sum(row["n_test"] for row in _record("robustness")["assets"])
    long_history = _record("long_history")["aggregate"]["total_predictions"]
    assert robustness > 0 and long_history > 0
    assert _claimed_predictions() == robustness + long_history


def test_market_count_equals_the_robustness_record():
    robustness = _record("robustness")
    assert _claimed_markets() == robustness["aggregate"]["n_assets"] == len(robustness["assets"])


def test_a_wrong_count_or_a_wrong_date_would_be_caught():
    claimed = _claimed_predictions()
    edited = CITATION.replace(f"{claimed:,}", f"{claimed + 1:,}")
    assert edited != CITATION
    assert _claimed_predictions(edited) == claimed + 1
    redated = re.sub(r'^date-released:.*$', 'date-released: "2026-01-01"', CITATION, flags=re.MULTILINE)
    assert _field("date-released", redated) == "2026-01-01" != _changelog_date(_field("version", redated))
