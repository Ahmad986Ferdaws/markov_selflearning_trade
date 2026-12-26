"""scripts/independent_rederivation.py exits 2 when it cannot hash the snapshot.

An unloadable pickle already printed SNAPSHOT UNREADABLE and returned 2, but
only around pd.read_pickle and the type check. A pickle that loads as a pandas
object and then fails in the squeeze or in snapshot_hash (one cell that
squeezes to a scalar, closes that are None, closes of mixed types) still
raised, and run as a script an uncaught exception is exit status 1: the code
the script defines as MISMATCH (engine or rule bug). Those now get the same
"wrong data on disk" verdict, before any hash line. A frame that does hash,
to a different digest, is still SNAPSHOT CHANGED.

Every case calls main() in-process on a pickle under tmp_path; the pinned
snapshot is not touched.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import scripts.independent_rederivation as rederivation


def _one_cell_without_close(tmp_path: Path) -> Path:
    path = tmp_path / "one_by_one.pkl"
    pd.DataFrame({"Open": [1.0]}).to_pickle(path)       # squeeze gives a scalar
    return path


def _close_of_nones(tmp_path: Path) -> Path:
    path = tmp_path / "close_none.pkl"
    pd.DataFrame({"Close": [None, None]}).to_pickle(path)
    return path


def _close_of_mixed_types(tmp_path: Path) -> Path:
    path = tmp_path / "mixed.pkl"
    pd.DataFrame({"Close": [1.0, "x"]}).to_pickle(path)
    return path


@pytest.mark.parametrize("make, named", [
    pytest.param(_one_cell_without_close, "AttributeError", id="one-cell-no-close"),
    pytest.param(_close_of_nones, "TypeError", id="close-of-nones"),
    pytest.param(_close_of_mixed_types, "TypeError", id="close-of-mixed-types"),
])
def test_a_snapshot_that_cannot_be_hashed_returns_two_and_names_the_path(
        make, named, tmp_path, capsys):
    path = make(tmp_path)

    rc = rederivation.main(["--snapshot", str(path)])

    out = capsys.readouterr().out
    assert rc == 2
    assert out == (f"SNAPSHOT UNREADABLE — {path}: {named} while hashing the closes; "
                   "re-pin it (evaluate-cli --refresh) before re-deriving.\n")
    for verdict in ("MISMATCH", "REPRODUCED", "SNAPSHOT CHANGED", "hash="):
        assert verdict not in out


def test_closes_that_hash_to_another_digest_are_still_snapshot_changed(tmp_path, capsys):
    path = tmp_path / "str_close.pkl"
    pd.DataFrame({"Close": ["a", "b", "c"]}).to_pickle(path)

    rc = rederivation.main(["--snapshot", str(path)])

    out = capsys.readouterr().out
    assert rc == 2
    assert out.splitlines()[0].startswith(f"snapshot={path}  rows=3  hash=")
    assert "SNAPSHOT CHANGED" in out
    assert "SNAPSHOT UNREADABLE" not in out


def test_keyboard_interrupt_while_hashing_still_propagates(tmp_path, monkeypatch):
    path = tmp_path / "closes.pkl"
    pd.DataFrame({"Close": [1.0, 2.0]}).to_pickle(path)

    def interrupted(closes):
        raise KeyboardInterrupt

    monkeypatch.setattr(rederivation, "snapshot_hash", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rederivation.main(["--snapshot", str(path)])
