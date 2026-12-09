"""`--help` on a study script must print help, not run the study.

None of the four studies used to read its arguments, so
`python scripts/robustness_study.py --help` (or a typo such as
`--symbols BTC-USD`) ran the whole study and rewrote the committed records
under results/. Each `main` now parses its arguments with an option-less
argparse parser as its first statement: `--help` exits 0 after printing, any
other argument exits 2, and both happen before a file is read or written.

Every call here passes an argument list that makes the parser exit, from an
empty tmp_path, so no study body runs and nothing can be written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import scripts.logic_depth_study as logic_depth
import scripts.long_history_study as long_history
import scripts.model_logic_study as model_logic
import scripts._verify_divergence as verify_divergence
import scripts.robustness_study as robustness

STUDIES = [
    (robustness, "results/robustness/"),
    (long_history, "results/long_history/"),
    (model_logic, "results/model_logic/"),
    (logic_depth, "results/logic_depth/"),
]
IDS = ["robustness", "long_history", "model_logic", "logic_depth"]


@pytest.mark.parametrize(("study", "out_dir"), STUDIES, ids=IDS)
def test_help_prints_and_exits_zero_without_touching_the_filesystem(
    study, out_dir, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        study.main(["--help"])

    assert excinfo.value.code == 0
    text = " ".join(capsys.readouterr().out.split())      # argparse wraps to the terminal width
    assert "Takes no options." in text
    assert f"rewrites {out_dir}" in text
    assert " ".join(study.__doc__.splitlines()[0].split()) in text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("study", "out_dir"), STUDIES, ids=IDS)
@pytest.mark.parametrize("argv", [["--bogus"], ["--symbols", "BTC-USD"], ["BTC-USD"], ["--he"]])
def test_any_other_argument_exits_two_before_anything_runs(
    study, out_dir, argv, tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as excinfo:
        study.main(argv)

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "unrecognized arguments" in captured.err
    assert captured.out == ""                             # not even the study banner
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(("study", "out_dir"), STUDIES, ids=IDS)
def test_the_command_line_reaches_the_parser_when_run_as_a_script(study, out_dir):
    # main(None) is an in-process call with no arguments (it must not read pytest's own
    # sys.argv), so the script entry point has to hand the real command line over itself.
    source = Path(study.__file__).read_text(encoding="utf-8")
    entry = source.rsplit('if __name__ == "__main__":', 1)[1]
    assert "main(sys.argv[1:])" in entry


# scripts/_verify_divergence.py reads (and, for a missing snapshot, fetches and pins)
# 3-year data, so its parser must run before load_or_fetch is ever reached.
def _refuse_to_load(*args, **kwargs):
    raise AssertionError("the verifier must not load or fetch a snapshot here")


def test_the_verifier_help_prints_and_exits_zero_without_loading_data(monkeypatch, capsys):
    monkeypatch.setattr(verify_divergence, "load_or_fetch", _refuse_to_load)

    with pytest.raises(SystemExit) as excinfo:
        verify_divergence.main(["--help"])

    assert excinfo.value.code == 0
    text = " ".join(capsys.readouterr().out.split())
    assert text.startswith("usage:")
    assert "Takes no options." in text
    assert "reads the 3-year snapshots" in text


def test_the_verifier_rejects_an_option_with_exit_two_before_loading_data(monkeypatch, capsys):
    monkeypatch.setattr(verify_divergence, "load_or_fetch", _refuse_to_load)

    with pytest.raises(SystemExit) as excinfo:
        verify_divergence.main(["--symbols", "BTC-USD"])

    assert excinfo.value.code == 2
    captured = capsys.readouterr()
    assert "unrecognized arguments" in captured.err
    assert captured.out == ""


def test_the_verifier_hands_the_command_line_to_its_parser():
    source = Path(verify_divergence.__file__).read_text(encoding="utf-8")
    entry = source.rsplit('if __name__ == "__main__":', 1)[1]
    assert "main(sys.argv[1:])" in entry
