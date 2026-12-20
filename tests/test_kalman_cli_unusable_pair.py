"""kalman-cli reports a pinned pair it cannot use as one line, not a traceback.

`pairs` / `walkforward` caught only FileNotFoundError. A pair whose pinned
histories barely overlap, or a pin with a missing close, escaped main() as a
ValueError traceback. evaluate-cli and regime-cli already print one line and
exit 1 for the same kind of failure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman import cli as kalman_cli


def _pin(path, start: str, n: int = 200) -> None:
    close = 100.0 + np.arange(n, dtype=float) * 0.1
    pd.DataFrame({"Open": close * 1.001, "Close": close},
                 index=pd.bdate_range(start, periods=n)).to_pickle(path)


@pytest.fixture
def snapshots(tmp_path, monkeypatch):
    """An empty data/snapshots under a private working directory."""
    snap_dir = tmp_path / "data" / "snapshots"
    snap_dir.mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    return snap_dir


def _stderr_lines(capsys) -> list[str]:
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    return captured.err.splitlines()


def test_a_pair_with_too_little_overlap_is_one_line_and_exit_1(snapshots, capsys):
    _pin(snapshots / "AAA_20y.pkl", "2020-01-01")
    _pin(snapshots / "BBB_20y.pkl", "2020-06-01")
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "AAA", "BBB"])
    assert exc.value.code == 1
    assert isinstance(exc.value.__cause__, ValueError)
    assert _stderr_lines(capsys) == [
        "kalman-cli: could not run pairs: pair overlap too short: 92 < 250"]


def test_walkforward_reports_the_same_pair_the_same_way(snapshots, capsys):
    _pin(snapshots / "AAA_20y.pkl", "2020-01-01")
    _pin(snapshots / "BBB_20y.pkl", "2020-06-01")
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["walkforward", "AAA", "BBB"])
    assert exc.value.code == 1
    assert _stderr_lines(capsys) == [
        "kalman-cli: could not run walkforward: pair overlap too short: 92 < 250"]


@pytest.mark.parametrize("error", [
    ValueError("walk_forward: 1 bar(s) have a missing close"),
    PermissionError("snapshot is not readable"),
])
def test_a_value_or_os_error_from_the_command_is_one_line_and_exit_1(error, monkeypatch, capsys):
    def failing_command(*args, **kwargs):
        raise error

    monkeypatch.setitem(kalman_cli.COMMANDS, "walkforward", failing_command)
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["walkforward", "AAA", "BBB"])
    assert exc.value.code == 1
    assert exc.value.__cause__ is error
    assert _stderr_lines(capsys) == [f"kalman-cli: could not run walkforward: {error}"]


def test_a_missing_snapshot_still_exits_2_and_says_nothing_is_fetched(snapshots, capsys):
    _pin(snapshots / "AAA_20y.pkl", "2020-01-01")
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["pairs", "AAA", "BBB"])
    assert exc.value.code == 2
    lines = _stderr_lines(capsys)
    assert lines[-1].startswith("kalman-cli: error: no pinned snapshot for that pair")
    assert "BBB_20y.pkl" in lines[-1]
    assert lines[-1].endswith("nothing is fetched live")


def test_an_error_that_is_not_about_the_pair_is_not_swallowed(monkeypatch):
    def broken_command(*args, **kwargs):
        raise RuntimeError("a bug, not a bad pair")

    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", broken_command)
    with pytest.raises(RuntimeError, match="a bug, not a bad pair"):
        kalman_cli.main(["pairs", "AAA", "BBB"])
