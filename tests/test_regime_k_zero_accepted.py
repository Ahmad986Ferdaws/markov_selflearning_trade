"""k = 0 is accepted everywhere k is checked: Settings, regime_feature and regime-cli.

k multiplies the trailing standard deviation, so k = 0 means "any positive
trailing mean is bull, any negative one is bear": a legitimate edge of the
grid, not an error. Existing tests only refuse negatives and NaN, so turning
any of the four `>= 0` bounds into `> 0` left the suite green. load_or_fetch is
monkeypatched for the CLI tests, so no snapshot is read and nothing is
downloaded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.cli import regime as cli
from app.config import Settings
from app.services import data_cache
from app.services.regime import regime_feature


def _history(rows: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    closes = 100 * np.cumprod(1 + rng.normal(0.0005, 0.02, rows))
    return pd.DataFrame({"Close": closes},
                        index=pd.date_range("2020-01-01", periods=rows, freq="D"))


@pytest.fixture
def served(monkeypatch):
    # run_phase0_report imports load_or_fetch lazily, so the patch on the
    # data_cache module is what it resolves at call time.
    frame = _history()
    monkeypatch.setattr(data_cache, "load_or_fetch",
                        lambda symbol, years=3, **kw: (frame, "synthetic"))


def test_settings_loads_regime_k_zero():
    assert Settings(_env_file=None, regime_k=0).regime_k == 0.0


def test_regime_feature_accepts_k_zero_and_labels_by_the_sign_of_the_mean():
    feature = regime_feature(_history(), window=5, k=0)

    # with k = 0 only a trailing mean of exactly zero is sideways
    assert feature.state in ("bull", "bear")
    assert sum(feature.p_next.values()) == pytest.approx(1.0)
    assert all(0.0 <= p <= 1.0 for p in feature.p_next.values())


def test_regime_cli_accepts_the_k_flag_at_zero(served, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None))

    cli.main(["--k", "0"])

    captured = capsys.readouterr()
    assert "Labelling: zscore (k=0.0)" in captured.out.splitlines()
    assert captured.err == ""


def test_regime_cli_accepts_regime_k_zero_from_the_settings(served, monkeypatch, capsys):
    monkeypatch.setattr(cli, "get_settings", lambda: Settings(_env_file=None, regime_k=0))

    cli.main([])

    captured = capsys.readouterr()
    assert "Labelling: zscore (k=0.0)" in captured.out.splitlines()
    assert captured.err == ""
