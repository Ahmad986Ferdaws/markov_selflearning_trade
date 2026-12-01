"""A symbol is validated before it becomes part of a snapshot file path.

load_pair_from_snapshots interpolated the caller's symbol straight into
`<snap_dir>/<symbol>_<years>y.pkl` and unpickled the result, so a symbol such
as '../snapshots/SPY' or '../../etc/x' named a file outside the snapshot
directory. The symbols come from kalman-cli's argv.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kalman import cli as kalman_cli
from kalman import data as data_module
from kalman.data import SYMBOL_PATTERN, load_pair_from_snapshots

SNAPSHOTS = Path(data_module.__file__).resolve().parent.parent / "data" / "snapshots"


@pytest.fixture
def no_filesystem(monkeypatch):
    """Fail loudly if a rejected call gets as far as building a path."""
    def boom(*a, **k):
        raise AssertionError("no path may be built for an invalid symbol or years")
    monkeypatch.setattr(data_module, "Path", boom)
    monkeypatch.setattr(data_module.pd, "read_pickle", boom)


@pytest.mark.parametrize("sym1, sym2", [
    ("../snapshots/SPY", "QQQ"),     # used to load data/snapshots/SPY_20y.pkl by another name
    ("SPY", "a/b"),
    ("", "QQQ"),
    ("SPY", ".."),
    ("SPY", "a\\b"),
    ("SPY\n", "QQQ"),
    (None, "QQQ"),
])
def test_a_path_like_symbol_is_rejected_before_any_path_is_built(sym1, sym2, tmp_path,
                                                                no_filesystem):
    with pytest.raises(ValueError, match="not a valid symbol"):
        load_pair_from_snapshots(sym1, sym2, snap_dir=tmp_path)


@pytest.mark.parametrize("years", [True, 0, -1, 2.5, "20", "../1"])
def test_years_must_be_a_positive_int(years, tmp_path, no_filesystem):
    with pytest.raises(ValueError, match="years must be a positive int"):
        load_pair_from_snapshots("SPY", "QQQ", years=years, snap_dir=tmp_path)


def test_a_valid_symbol_still_reaches_the_missing_snapshot_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="pinned snapshot"):
        load_pair_from_snapshots("BTC-USD", "EURUSD=X", years=1, snap_dir=tmp_path)


def test_every_pinned_snapshot_symbol_matches_the_pattern():
    stems = sorted({f.stem.rsplit("_", 1)[0] for f in SNAPSHOTS.glob("*.pkl")})
    assert {"SPY", "QQQ", "BTC-USD", "EURUSD=X"} <= set(stems)
    assert [s for s in stems if not SYMBOL_PATTERN.fullmatch(s)] == []


@pytest.mark.parametrize("symbol", ["BRK.B", "^GSPC", "ES=F", "spy", "0700.HK"])
def test_common_ticker_spellings_match_the_pattern(symbol):
    assert SYMBOL_PATTERN.fullmatch(symbol)


@pytest.mark.parametrize("argv", [["pairs", "../x", "QQQ"], ["walkforward", "SPY", "a/b"]])
def test_kalman_cli_rejects_a_path_like_symbol_as_a_usage_error(argv, monkeypatch, capsys):
    def boom(*symbols):
        raise AssertionError("a pair command must not be dispatched for an invalid symbol")
    monkeypatch.setitem(kalman_cli.COMMANDS, "pairs", boom)
    monkeypatch.setitem(kalman_cli.COMMANDS, "walkforward", boom)
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(argv)
    assert exc.value.code == 2
    assert "not a valid symbol" in capsys.readouterr().err
