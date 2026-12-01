"""The two logic studies must say why they cannot run, not crash.

`_configs()` globs results/robustness and results/long_history relative to the
current directory. Run from anywhere but the repository root it returns [],
and both studies used to die inside their aggregate with a message that named
neither the cause nor the fix: model_logic_study with `ValueError: min()
iterable argument is empty`, logic_depth_study with `ZeroDivisionError: float
division by zero`. Both now print one line to stderr and exit with status 2
before anything is created.

Each `main()` is called from an empty tmp_path, so no record is found, no
snapshot is read and nothing under the real results/ can be written.
"""

from __future__ import annotations

import pytest

import scripts.logic_depth_study as logic_depth
import scripts.model_logic_study as model_logic


@pytest.mark.parametrize("study", [model_logic, logic_depth], ids=["model_logic", "logic_depth"])
def test_main_exits_two_with_a_message_and_creates_nothing(study, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert model_logic._configs() == []           # the premise: no records from here

    with pytest.raises(SystemExit) as excinfo:
        study.main()

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "no per-asset run records found" in captured.err
    assert "results/robustness" in captured.err and "results/long_history" in captured.err
    assert "from the repository root" in captured.err
    assert captured.out == ""                     # not even the study banner
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("study", [model_logic, logic_depth], ids=["model_logic", "logic_depth"])
def test_an_empty_results_tree_is_reported_the_same_way(study, tmp_path, monkeypatch, capsys):
    (tmp_path / "results" / "robustness").mkdir(parents=True)
    (tmp_path / "results" / "long_history").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        study.main()

    assert excinfo.value.code == 2
    assert "no per-asset run records found" in capsys.readouterr().err
    assert not (tmp_path / "results" / "model_logic").exists()
    assert not (tmp_path / "results" / "logic_depth").exists()
