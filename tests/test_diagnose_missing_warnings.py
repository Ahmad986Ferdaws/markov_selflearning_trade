"""diagnose-cli says the honesty gates were not recorded when the field is absent.

as_run_record (app/cli/diagnose.py) treats `warnings` as optional, and
format_diagnosis defaulted a missing field to an empty list, so a record
whose run did fire gates but whose `warnings` key was dropped narrated
"-- Honesty gates (0 fired) --" / "(none)": a clean bill of health the record
never gave. A missing field now reads as "not recorded"; an empty list still
means the run recorded that no gate fired.

Offline: reads the committed BTC record, which carries fired gates.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.cli.diagnose import format_diagnosis, main

BTC = Path("results/BTC-USD_4a150b23.json")


def _btc() -> dict:
    return json.loads(BTC.read_text(encoding="utf-8"))


def _gate_block(text: str) -> list[str]:
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("-- Honesty gates"))
    return lines[start:lines.index("", start)]


def test_the_committed_record_did_fire_gates():
    record = _btc()

    assert record["warnings"]           # the premise: dropping the key hides real gates
    block = _gate_block(format_diagnosis(record))
    assert block[0] == f"-- Honesty gates ({len(record['warnings'])} fired) --"
    assert block[1:] == [f"  ! {w}" for w in record["warnings"]]


def test_a_record_without_a_warnings_field_is_narrated_as_not_recorded():
    record = _btc()
    record.pop("warnings")

    out = format_diagnosis(record)

    assert _gate_block(out) == [
        "-- Honesty gates (not recorded) --",
        "  this record has no warnings field; whether a gate fired is unknown",
    ]
    assert "0 fired" not in out
    assert "(none)" not in out


def test_an_empty_warnings_list_still_says_zero_fired():
    record = _btc()
    record["warnings"] = []

    out = format_diagnosis(record)

    assert _gate_block(out) == ["-- Honesty gates (0 fired) --", "  (none)"]
    assert "not recorded" not in out


def test_the_cli_prints_not_recorded_for_a_file_without_the_field(tmp_path, capsys):
    record = _btc()
    del record["warnings"]
    path = tmp_path / "no_warnings.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    main([str(path)])

    out = capsys.readouterr().out
    assert "-- Honesty gates (not recorded) --" in out
    assert "0 fired" not in out
