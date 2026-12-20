"""regime-cli refuses --k when REGIME_MODE=absolute instead of ignoring it.

Absolute mode labels with REGIME_BULL_THRESH / REGIME_BEAR_THRESH and never
reads k, so `regime-cli --k 0.1` and `--k 3.0` printed the same report without a
word. A flag that cannot act is now a usage error. REGIME_K from .env stays
silently inert in absolute mode, as .env.example documents. run_phase0_report is
replaced by a recorder, so nothing is read from disk.
"""

from __future__ import annotations

import pytest

from app.cli import regime as cli
from app.config import Settings


@pytest.fixture
def report_calls(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    monkeypatch.setattr(cli, "run_phase0_report", recorder)
    return calls


def _use_mode(monkeypatch, mode: str) -> None:
    settings = Settings(_env_file=None, regime_mode=mode, regime_k=0.5)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)


def test_k_in_absolute_mode_is_a_usage_error_and_no_report_is_built(
        monkeypatch, report_calls, capsys):
    _use_mode(monkeypatch, "absolute")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--k", "0.3"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert ("regime-cli: error: --k has no effect when REGIME_MODE=absolute "
            "(labels use REGIME_BULL_THRESH / REGIME_BEAR_THRESH)") in captured.err
    assert captured.out == ""
    assert report_calls == []


def test_absolute_mode_without_the_flag_still_runs(monkeypatch, report_calls, capsys):
    _use_mode(monkeypatch, "absolute")
    cli.main([])
    [kwargs] = report_calls
    assert kwargs["mode"] == "absolute"
    assert kwargs["k"] == 0.5           # REGIME_K is forwarded and inert, not refused
    assert capsys.readouterr().out == "REPORT\n"


def test_zscore_mode_forwards_the_flag(monkeypatch, report_calls):
    _use_mode(monkeypatch, "zscore")
    cli.main(["--k", "0.3"])
    [kwargs] = report_calls
    assert (kwargs["mode"], kwargs["k"]) == ("zscore", 0.3)


def test_the_help_text_says_the_flag_is_refused_in_absolute_mode():
    text = " ".join(cli.build_parser().format_help().split())
    assert "refused when REGIME_MODE=absolute" in text
