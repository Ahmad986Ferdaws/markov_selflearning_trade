"""Every way a damaged pin fails to unpickle is a ValueError naming the file.

_read_pinned_frame converted UnpicklingError, EOFError, AttributeError,
ImportError and IndexError. A corrupted pickle raises other types as well: an
unsupported protocol byte and undecodable text are bare ValueErrors with no file
name in them, and a bad frame length or a reduce call on the wrong arguments
raised OverflowError and TypeError, which `kalman-cli pairs` let through as a
traceback. The four byte strings below are one of each.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman import cli as kalman_cli
from kalman.data import _read_pinned_frame

DAMAGED = [
    (b"\x80\x18.", "ValueError"),                                    # unsupported pickle protocol: 24
    (b"\x80\x04\x95" + b"\xff" * 8 + b".", "OverflowError"),         # FRAME length exceeds the maximum
    (b"cbuiltins\nint\n(S'a'\nS'b'\nS'c'\nS'd'\ntR.", "TypeError"),  # int('a', 'b', 'c', 'd')
    (b"\x80\x04\x8c\x02\xff\xfe.", "UnicodeDecodeError"),            # a short string that is not UTF-8
]
IDS = [name for _, name in DAMAGED]


def _pin(path, n: int = 600) -> None:
    close = 100.0 + np.arange(n, dtype=float) * 0.1
    pd.DataFrame({"Open": close * 1.001, "Close": close},
                 index=pd.bdate_range("2020-01-01", periods=n)).to_pickle(path)


@pytest.mark.parametrize("payload, original", DAMAGED, ids=IDS)
def test_a_damaged_pickle_is_a_value_error_naming_the_file_and_the_original_type(
        payload, original, tmp_path):
    path = tmp_path / "AAA_20y.pkl"
    path.write_bytes(payload)

    with pytest.raises(ValueError) as exc:
        _read_pinned_frame(path)

    message = str(exc.value)
    assert message.startswith(f"{path}: not a readable pinned snapshot (")
    assert f"({original}: " in message
    assert type(exc.value.__cause__).__name__ == original


@pytest.mark.parametrize("payload, original", DAMAGED, ids=IDS)
def test_kalman_cli_reports_the_damaged_leg_as_one_line_and_exit_1(
        payload, original, tmp_path, monkeypatch, capsys):
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True)
    (snap_dir / "AAA_20y.pkl").write_bytes(payload)
    _pin(snap_dir / "BBB_20y.pkl")
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "AAA", "BBB"])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("kalman-cli: could not run pairs: ")
    assert "AAA_20y.pkl" in lines[0]
    assert original in lines[0]


def test_a_missing_file_is_still_a_file_not_found_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        _read_pinned_frame(tmp_path / "AAA_20y.pkl")
