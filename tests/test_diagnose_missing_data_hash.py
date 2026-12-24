"""diagnose-cli prints a missing data hash as n/a and refuses one that is not a string.

format_diagnosis (app/cli/diagnose.py) built its header from
`str(rec.get('data_hash', ''))[:12]`: a record with no hash printed
"(data , n=...", a JSON null printed "(data None, ..." and a number printed
its first twelve digits as if they were a hash. Absent is not empty (the
same rule as the missing warnings field and the missing trade count): the
header now says "data n/a", and as_run_record refuses a data_hash that is
not a string, as it already does for the symbol.

Offline: hand-built records.
"""

from __future__ import annotations

import pytest

from app.cli.diagnose import NotARunRecord, as_run_record, format_diagnosis


def _minimal() -> dict:
    return {"accuracy": {"hit_rate": 0.9, "persistence_hit_rate": 0.9,
                         "balanced_accuracy": 0.8, "persistence_balanced": 0.8, "n": 40}}


def _header(rec: dict) -> str:
    return format_diagnosis(rec).splitlines()[0]


def test_a_record_without_a_data_hash_says_na_in_the_header():
    assert _header(_minimal()) == "=== Diagnosis: ? (data n/a, n=40 held-out days) ==="


def test_an_empty_data_hash_also_says_na():
    assert _header({**_minimal(), "data_hash": ""}) == (
        "=== Diagnosis: ? (data n/a, n=40 held-out days) ===")


@pytest.mark.parametrize("data_hash", [None, 12345678901234, 0.5, True, ["abc"]])
def test_a_data_hash_that_is_not_a_string_is_refused_by_name(data_hash):
    rec = {**_minimal(), "data_hash": data_hash}

    with pytest.raises(NotARunRecord, match="run record 'data_hash' must be a string"):
        as_run_record(rec)
    with pytest.raises(NotARunRecord, match="data_hash"):
        format_diagnosis(rec)


def test_a_recorded_hash_still_prints_its_first_twelve_characters():
    header = _header({**_minimal(), "symbol": "X", "data_hash": "abcdef0123456789"})

    assert header == "=== Diagnosis: X (data abcdef012345, n=40 held-out days) ==="
    assert "data abcdef012345" in header


def test_a_short_recorded_hash_is_printed_whole():
    assert "(data abc," in _header({**_minimal(), "data_hash": "abc"})
