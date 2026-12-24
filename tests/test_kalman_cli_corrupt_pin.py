"""kalman-cli reports a damaged pinned snapshot as one line, not a traceback.

#972 made `pairs` / `walkforward` catch ValueError and OSError. A truncated or
empty pickle raises neither (UnpicklingError, EOFError), and a pickle that holds
something other than a frame failed later with an AttributeError. The loader now
turns each of those into a ValueError that names the file.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

from kalman import cli as kalman_cli
from kalman.data import load_pair_from_snapshots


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


def _truncate(path) -> None:
    path.write_bytes(path.read_bytes()[:200])


def _empty(path) -> None:
    path.write_bytes(b"")


def _not_a_frame(path) -> None:
    path.write_bytes(pickle.dumps({"a": 1}))


def _stderr_lines(capsys) -> list[str]:
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    return captured.err.splitlines()


@pytest.mark.parametrize("damage, reason", [
    (_truncate, "not a readable pinned snapshot (UnpicklingError"),
    (_empty, "not a readable pinned snapshot (EOFError"),
    (_not_a_frame, "pinned snapshot holds a dict, not a DataFrame"),
])
def test_a_damaged_pin_is_one_line_naming_the_file_and_exit_1(damage, reason, snapshots, capsys):
    damage(snapshots / "AAA_20y.pkl")
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "AAA", "BBB"])
    assert exc.value.code == 1
    assert isinstance(exc.value.__cause__, ValueError)
    lines = _stderr_lines(capsys)
    assert len(lines) == 1
    assert lines[0].startswith("kalman-cli: could not run pairs: ")
    assert "AAA_20y.pkl" in lines[0]
    assert reason in lines[0]


def test_walkforward_reports_a_truncated_second_leg_the_same_way(snapshots, capsys):
    _truncate(snapshots / "BBB_20y.pkl")
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["walkforward", "AAA", "BBB"])
    assert exc.value.code == 1
    lines = _stderr_lines(capsys)
    assert len(lines) == 1
    assert lines[0].startswith("kalman-cli: could not run walkforward: ")
    assert "BBB_20y.pkl" in lines[0]


def test_the_loader_raises_a_value_error_that_keeps_the_original_cause(snapshots):
    _truncate(snapshots / "AAA_20y.pkl")
    with pytest.raises(ValueError, match=r"AAA_20y\.pkl: not a readable pinned snapshot") as exc:
        load_pair_from_snapshots("AAA", "BBB")
    assert isinstance(exc.value.__cause__, pickle.UnpicklingError)


def test_two_good_pins_still_load(snapshots):
    pair = load_pair_from_snapshots("AAA", "BBB")
    assert len(pair) == 600
    assert (pair.name1, pair.name2) == ("AAA", "BBB")


def test_a_missing_pin_still_exits_2(snapshots, capsys):
    (snapshots / "AAA_20y.pkl").unlink()
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "AAA", "BBB"])
    assert exc.value.code == 2
    lines = _stderr_lines(capsys)
    assert lines[-1].startswith("kalman-cli: error: no pinned snapshot for that pair")
    assert "AAA_20y.pkl" in lines[-1]
