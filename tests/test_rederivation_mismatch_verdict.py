"""scripts/independent_rederivation.py exits 1 with MISMATCH when the numbers differ.

CI runs the re-derivation and relies on a non-zero exit when the recomputed
numbers are not the headline's. The existing tests reach REPRODUCED (exit 0),
SNAPSHOT CHANGED and SNAPSHOT MISSING (exit 2), but never the MISMATCH branch:
`return 0 if ok else 1` could always return 0, and the switch-attempt counter
could never count, without a test failing.

Here main() runs in-process on a planted four-step return cycle whose hash is
monkeypatched in as the expected one, so the snapshot check passes and the
scoring loop sees numbers that are nothing like the headline's. Every scored
day is a switch day and a switch attempt, so the counters are non-zero too.
Nothing is read from data/ and nothing is written outside tmp_path.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import scripts.independent_rederivation as rederivation


def _planted_snapshot(tmp_path) -> tuple[str, pd.DataFrame]:
    steps = np.tile([0.03, -0.01, -0.03, 0.01], 150)
    closes = np.concatenate([[100.0], 100.0 * np.cumprod(1 + steps)])
    idx = pd.date_range("2020-01-01", periods=len(closes), freq="D")
    frame = pd.DataFrame({"Close": closes}, index=idx)
    path = tmp_path / "planted.pkl"
    frame.to_pickle(path)
    return str(path), frame


def test_numbers_that_differ_from_the_headline_exit_one_with_mismatch(tmp_path, monkeypatch, capsys):
    path, frame = _planted_snapshot(tmp_path)
    monkeypatch.setattr(rederivation, "EXPECTED_HASH", rederivation.snapshot_hash(frame["Close"]))
    monkeypatch.setattr(rederivation, "WINDOW", 2)
    monkeypatch.setattr(rederivation, "K", 0.5)

    rc = rederivation.main(["--snapshot", path])
    out = capsys.readouterr().out

    assert rc == 1
    assert "predictions=179  switch_days=179  switch_attempts=179" in out
    assert "model hits=90 (50.28%)   persistence hits=0 (0.00%)" in out
    assert out.strip().splitlines()[-1].startswith("MISMATCH")
    assert "REPRODUCED" not in out
    assert "SNAPSHOT CHANGED" not in out and "SNAPSHOT MISSING" not in out
