"""regime-cli forwards REGIME_BULL_THRESH and REGIME_BEAR_THRESH from the settings.

They are the only two settings that label anything in absolute mode, which
regime-cli can now reach through REGIME_MODE, yet replacing both forwards by the
default 0.02 / -0.02 passed the suite: every CLI test used the defaults.
run_phase0_report is replaced by a recorder, so nothing is read from disk.
"""

from __future__ import annotations

from app.cli import regime as cli
from app.config import Settings


def test_regime_cli_forwards_both_absolute_thresholds_from_settings(monkeypatch):
    calls: list[dict] = []

    def recorder(**kwargs):
        calls.append(kwargs)
        return "REPORT"

    # neither threshold is the code default (0.02 / -0.02), nor the other's mirror
    settings = Settings(_env_file=None, regime_mode="absolute",
                        regime_bull_thresh=0.001, regime_bear_thresh=-0.003)
    monkeypatch.setattr(cli, "run_phase0_report", recorder)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    cli.main([])

    [kwargs] = calls
    assert kwargs["bull_thresh"] == 0.001
    assert kwargs["bear_thresh"] == -0.003
    assert kwargs["mode"] == "absolute"
