"""A pin pickled against a missing module or attribute is one line, not a traceback.

tests/test_kalman_cli_corrupt_pin.py damages a pin by truncating it
(UnpicklingError), emptying it (EOFError) and storing a dict. A pin written
under another pandas version fails differently: the pickle names a module or
an attribute that does not exist here, and pandas.read_pickle raises
ModuleNotFoundError or AttributeError. kalman/data.py turns both into a
ValueError that names the file; without them kalman-cli would print a
traceback, because main() only catches ValueError and OSError.

The two payloads are protocol-0 pickles made of a single GLOBAL opcode that
fails to resolve: they import nothing real and execute no code.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from kalman import cli as kalman_cli
from kalman.data import load_pair_from_snapshots

MISSING_MODULE = b"cnonexistent_module_xyz\nThing\n."
MISSING_ATTRIBUTE = b"cbuiltins\nno_such_name_xyz\n."

PAYLOADS = pytest.mark.parametrize("payload, reason", [
    (MISSING_MODULE, "not a readable pinned snapshot "
                     "(ModuleNotFoundError: No module named 'nonexistent_module_xyz')"),
    (MISSING_ATTRIBUTE, "not a readable pinned snapshot (AttributeError: "),
], ids=["missing-module", "missing-attribute"])


def _pin(path, n: int = 600) -> None:
    close = 100.0 + np.arange(n, dtype=float) * 0.1
    pd.DataFrame({"Open": close * 1.001, "Close": close},
                 index=pd.bdate_range("2020-01-01", periods=n)).to_pickle(path)


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    """Two good 600-bar pins under a private working directory."""
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True)
    _pin(snap_dir / "AAA_20y.pkl")
    _pin(snap_dir / "BBB_20y.pkl")
    monkeypatch.chdir(tmp_path)
    return snap_dir


@PAYLOADS
@pytest.mark.parametrize("leg", ["AAA", "BBB"])
def test_the_loader_names_the_file_and_the_reason(leg, payload, reason, snapshots):
    (snapshots / f"{leg}_20y.pkl").write_bytes(payload)

    with pytest.raises(ValueError, match=re.escape(f"{leg}_20y.pkl: {reason}")):
        load_pair_from_snapshots("AAA", "BBB")


@PAYLOADS
@pytest.mark.parametrize("command", ["pairs", "walkforward"])
def test_the_cli_reports_it_as_one_line_and_exits_1(command, payload, reason, snapshots, capsys):
    (snapshots / "AAA_20y.pkl").write_bytes(payload)

    with pytest.raises(SystemExit) as exc:
        kalman_cli.main([command, "AAA", "BBB"])

    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    lines = captured.err.splitlines()
    assert len(lines) == 1
    assert lines[0].startswith(f"kalman-cli: could not run {command}: ")
    assert "AAA_20y.pkl" in lines[0]
    assert reason in lines[0]
