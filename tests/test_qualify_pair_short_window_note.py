"""A pair qualified on fewer bars than min_overlap must say so in its verdict.

qualify_pair computed overlap_ok = n >= min_overlap, but neither the verdict
nor summary() used it and nothing else in kalman/ reads it: 200 training bars
against the default 500 still read 'diagnostics unremarkable'.
"""

from __future__ import annotations

import pytest

from kalman.data import synthetic_pair
from kalman.pairs import qualify_pair

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# successful qualify_pair call and is already visible, unfiltered, in
# tests/test_kalman_research.py; it is not repeated here.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

UNREMARKABLE = "diagnostics unremarkable (NOT proof of edge)"
NOTE = "only 200 training bars, fewer than the 500 required"


def _pair():
    return synthetic_pair(n=400, seed=10)[0]


def test_a_window_shorter_than_min_overlap_is_named_in_the_verdict_and_summary():
    d = qualify_pair(_pair(), train_end=200)            # default min_overlap=500
    assert d.n_train == 200
    assert d.overlap_ok is False
    assert NOTE in d.verdict
    assert NOTE in d.summary()
    assert "diagnostics unremarkable" not in d.verdict
    assert "diagnostics unremarkable" not in d.summary()


def test_the_same_window_with_a_satisfied_min_overlap_is_still_unremarkable():
    d = qualify_pair(_pair(), train_end=200, min_overlap=100)
    assert d.overlap_ok is True
    assert d.verdict == UNREMARKABLE


def test_a_window_of_exactly_min_overlap_bars_gets_no_note():
    d = qualify_pair(_pair(), train_end=200, min_overlap=200)
    assert d.overlap_ok is True
    assert d.verdict == UNREMARKABLE
    assert "fewer than" not in qualify_pair(_pair(), train_end=200, min_overlap=200).summary()


def test_the_note_counts_the_bars_actually_used():
    d = qualify_pair(_pair(), train_end=200, min_overlap=201)
    assert d.overlap_ok is False
    assert d.verdict == "only 200 training bars, fewer than the 201 required"
