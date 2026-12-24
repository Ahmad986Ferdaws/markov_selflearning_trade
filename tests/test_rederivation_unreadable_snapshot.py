"""scripts/independent_rederivation.py reports an unreadable snapshot as exit 2.

Only FileNotFoundError used to be caught around pd.read_pickle. A truncated
pin, an empty file, garbage bytes, a directory or a pickle of something that
is not a frame each raised an uncaught exception, so the process exited 1:
the code the script defines as MISMATCH (engine or rule bug). CI runs the
script on every push, so a damaged pickle would have been reported as a rule
bug. Each now prints SNAPSHOT UNREADABLE and returns 2, alongside the other
'wrong data on disk' verdicts, before any hash or scoring line.

Every case calls main() in-process on a path under tmp_path; the pinned
snapshot is only read (its first 2000 bytes), never written.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import scripts.independent_rederivation as rederivation

PINNED = Path(__file__).resolve().parent.parent / "data" / "snapshots" / "BTC-USD_3y.pkl"


def _garbage(tmp_path: Path) -> Path:
    path = tmp_path / "garbage.pkl"
    path.write_bytes(b"not a pickle at all")
    return path


def _empty(tmp_path: Path) -> Path:
    path = tmp_path / "empty.pkl"
    path.write_bytes(b"")
    return path


def _truncated_pin(tmp_path: Path) -> Path:
    path = tmp_path / "truncated.pkl"
    path.write_bytes(PINNED.read_bytes()[:2000])
    return path


def _pickled_dict(tmp_path: Path) -> Path:
    path = tmp_path / "dict.pkl"
    path.write_bytes(pickle.dumps({"Close": [1.0, 2.0, 3.0]}))
    return path


def _directory(tmp_path: Path) -> Path:
    path = tmp_path / "a_directory.pkl"
    path.mkdir()
    return path


@pytest.mark.parametrize("make, named", [
    pytest.param(_garbage, "UnpicklingError", id="garbage-bytes"),
    pytest.param(_empty, "EOFError", id="empty-file"),
    pytest.param(_truncated_pin, "UnpicklingError", id="truncated-pin"),
    pytest.param(_pickled_dict, "dict", id="pickled-dict"),
    pytest.param(_directory, "IsADirectoryError", id="directory"),
])
def test_unreadable_snapshot_returns_two_and_names_the_path(make, named, tmp_path, capsys):
    path = make(tmp_path)
    rc = rederivation.main(["--snapshot", str(path)])
    out = capsys.readouterr().out
    assert rc == 2
    assert out.startswith(f"SNAPSHOT UNREADABLE — {path}: {named}")
    assert "re-pin" in out
    assert len(out.strip().splitlines()) == 1
    for verdict in ("REPRODUCED", "MISMATCH", "hash=", "SNAPSHOT MISSING", "SNAPSHOT CHANGED"):
        assert verdict not in out


def test_missing_file_keeps_its_own_wording(tmp_path, capsys):
    absent = tmp_path / "absent.pkl"
    rc = rederivation.main(["--snapshot", str(absent)])
    out = capsys.readouterr().out
    assert rc == 2
    assert out == (f"SNAPSHOT MISSING — {absent} does not exist; re-pin it "
                   "(evaluate-cli --refresh) before re-deriving.\n")


def test_frame_without_a_close_column_is_still_snapshot_changed(tmp_path, capsys):
    idx = pd.bdate_range("2020-01-01", periods=50)
    path = tmp_path / "no_close.pkl"
    pd.DataFrame({"Open": np.arange(50.0), "High": np.arange(50.0)}, index=idx).to_pickle(path)
    rc = rederivation.main(["--snapshot", str(path)])
    out = capsys.readouterr().out
    assert rc == 2
    assert out.splitlines()[0].startswith(f"snapshot={path}  rows=50  hash=")
    assert out.splitlines()[1] == ("SNAPSHOT CHANGED — the pickle on disk is not the pinned data "
                                   "the headline was computed on; re-pin before re-deriving.")
    assert "SNAPSHOT UNREADABLE" not in out


def test_pickled_series_reaches_the_hash_check_instead_of_a_traceback(tmp_path, capsys):
    idx = pd.bdate_range("2020-01-01", periods=50)
    path = tmp_path / "series.pkl"
    pd.Series(np.arange(50.0), index=idx).to_pickle(path)
    rc = rederivation.main(["--snapshot", str(path)])
    out = capsys.readouterr().out
    assert rc == 2
    assert "SNAPSHOT CHANGED" in out and "SNAPSHOT UNREADABLE" not in out


def test_keyboard_interrupt_while_loading_still_propagates(tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(rederivation.pd, "read_pickle", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rederivation.main(["--snapshot", str(tmp_path / "any.pkl")])


def test_docstring_and_readme_name_the_unreadable_case():
    assert "UNREADABLE" in rederivation.__doc__
    readme = (Path(rederivation.__file__).resolve().parent / "README.md").read_text(encoding="utf-8")
    assert "`2` snapshot missing, unreadable or changed" in readme


def test_the_script_still_has_no_app_imports():
    source = Path(rederivation.__file__).read_text(encoding="utf-8")
    assert "import app" not in source and "from app" not in source
