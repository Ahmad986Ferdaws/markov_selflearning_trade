"""Each hit-rate lane carries its final value as an accessible name.

The inline script resets every lane's ``.val`` to 0.0% as soon as it runs and only
counts up when the race scrolls into view, so a reader of the DOM text before that
is told all three predictors score 0.0%. Each ``.lane`` therefore is ``role="img"``
with an ``aria-label`` that states the real hit-rate, tied here to the lane's own
``data-w``, its ``.val`` target and the pinned headline record. Regexes only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
INDEX = ROOT / "design" / "index.html"
HEADLINE = ROOT / "results" / "BTC-USD_4a150b23.json"

_LANE = re.compile(
    r'(<div class="lane (\w)"[^>]*>)(.*?<div class="val" data-to="([^"]+)" data-suf="%">[^<]*</div>)', re.DOTALL
)
_ATTRIBUTE = r'\b{name}="([^"]*)"'
_FIELD_BY_LANE = {"m": "hit_rate", "p": "persistence_hit_rate", "n": "naive_hit_rate"}
_NAME_BY_LANE = {"m": "Markov model", "p": "Persistence", "n": "Naive"}


def _attribute(tag: str, name: str) -> str | None:
    found = re.search(_ATTRIBUTE.format(name=re.escape(name)), tag)
    return found.group(1) if found else None


def _lanes() -> list[tuple[str, str, str]]:
    """(opening tag, lane letter, data-to of the .val inside) for each race lane."""
    lanes = [(tag, letter, target) for tag, letter, _, target in _LANE.findall(INDEX.read_text(encoding="utf-8"))]
    assert [letter for _, letter, _ in lanes] == ["m", "p", "n"], f"unexpected race lanes: {lanes}"
    return lanes


def _label_percentage(tag: str) -> str:
    label = _attribute(tag, "aria-label")
    assert label is not None, f"lane has no aria-label: {tag}"
    found = re.findall(r"(\d+\.\d)% hit-rate$", label)
    assert len(found) == 1, f"aria-label does not end with '<value>% hit-rate': {label!r}"
    return found[0]


def test_every_lane_is_exposed_as_one_image_with_a_label():
    for tag, _, _ in _lanes():
        assert _attribute(tag, "role") == "img", f"lane is not role=img: {tag}"
        assert _attribute(tag, "aria-label"), f"lane has no aria-label: {tag}"


def test_every_lane_label_names_its_predictor():
    for tag, letter, _ in _lanes():
        assert _attribute(tag, "aria-label").startswith(_NAME_BY_LANE[letter])


def test_the_label_percentage_equals_the_bar_width_and_the_count_up_target():
    for tag, _, target in _lanes():
        percentage = _label_percentage(tag)
        assert percentage == _attribute(tag, "data-w")
        assert percentage == target


def test_the_label_percentage_equals_the_pinned_headline_record():
    accuracy = json.loads(HEADLINE.read_text(encoding="utf-8"))["accuracy"]
    for tag, letter, _ in _lanes():
        assert f"{_label_percentage(tag)}%" == f"{accuracy[_FIELD_BY_LANE[letter]]:.1%}"
