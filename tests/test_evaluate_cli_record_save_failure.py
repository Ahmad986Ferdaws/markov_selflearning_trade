"""evaluate-cli reports a run record it cannot save as one line, not a traceback.

`path = save_run_record(report)` was the only step of main() left outside a
handler: a read-only results/ (OSError) or an existing record whose bytes differ
(ValueError from the content-addressed check) ended a finished run in a raw
traceback after the whole report had been printed. The CLI now exits 2 with one
`evaluate-cli: could not save the run record: ...` line; the refusal itself is
unchanged. The run is the committed BTC snapshot and every record is written
under tmp_path, never results/.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli
from app.config import Settings
from app.services.data_cache import save_run_record

ARGV = ["--symbol", "BTC-USD"]
PREFIX = "evaluate-cli: could not save the run record: "


def _pinned_settings() -> Settings:
    # explicit kwargs outrank any exported EVAL_*/FEE_PCT/REGIME_* in the shell
    return Settings(_env_file=None, regime_symbol="BTC-USD", eval_train_frac=0.7,
                    eval_grid_windows="10,20,30", eval_grid_k="0.2,0.35,0.5,0.75",
                    fee_pct=0.3, slippage_pct=0.5, llm_provider="none")


@pytest.fixture(autouse=True)
def offline_settings(monkeypatch):
    monkeypatch.setattr(evaluate_cli, "get_settings", _pinned_settings)


def _save_under(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(evaluate_cli, "save_run_record",
                        lambda report, **kwargs: save_run_record(report, tmp_path))


def test_a_record_that_cannot_be_written_is_one_line_and_exit_2(monkeypatch, capsys):
    def refusing_save_run_record(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(evaluate_cli, "save_run_record", refusing_save_run_record)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(ARGV)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == PREFIX + "[Errno 13] Permission denied\n"
    assert "=== Daily Evaluation: BTC-USD ===" in captured.out     # the report was printed first
    assert "[record] saved" not in captured.out


def test_a_tampered_existing_record_is_refused_in_one_line_and_left_alone(
        monkeypatch, tmp_path, capsys):
    _save_under(monkeypatch, tmp_path)
    evaluate_cli.main(ARGV)
    capsys.readouterr()
    (record,) = tmp_path.iterdir()
    tampered = record.read_bytes() + b"\n"
    record.write_bytes(tampered)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(ARGV)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err.startswith(PREFIX + "existing content-addressed record differs:")
    assert captured.err.count("\n") == 1
    assert "[record] saved" not in captured.out
    assert record.read_bytes() == tampered
    assert list(tmp_path.iterdir()) == [record]


def test_a_normal_run_still_ends_with_the_saved_record_line(monkeypatch, tmp_path, capsys):
    _save_under(monkeypatch, tmp_path)

    evaluate_cli.main(ARGV)

    captured = capsys.readouterr()
    (record,) = tmp_path.iterdir()
    assert captured.out.splitlines()[-1] == f"[record] saved -> {record}"
    assert captured.err == ""
