"""data/README.md discloses two flaws of the committed three-year crypto pins.

Each `*-USD_3y` pin misses the calendar day before its last bar, and its last
bar was pulled while that day was still open. The pins cannot be corrected
(every published number names their hash), so the README says so. These tests
hold the README's wording to the committed data.

Offline: reads only data/snapshots/ and data/README.md.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import app

ROOT = Path(app.__file__).resolve().parent.parent
SNAPSHOTS = ROOT / "data" / "snapshots"
README = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
CRYPTO_3Y = sorted(SNAPSHOTS.glob("*-USD_3y.pkl"))
ONE_DAY = pd.Timedelta(days=1)


def test_there_are_nine_three_year_crypto_pins_as_the_readme_says():
    assert len(CRYPTO_3Y) == 9
    assert "The nine `*-USD_3y` pins" in README


@pytest.mark.parametrize("path", CRYPTO_3Y, ids=[p.name for p in CRYPTO_3Y])
def test_the_only_gap_in_a_three_year_crypto_pin_is_two_days_before_its_last_bar(path: Path):
    steps = pd.read_pickle(path).index.to_series().diff().dropna()
    gaps = steps[steps > ONE_DAY]
    assert list(gaps.index) == [steps.index[-1]]
    assert gaps.iloc[0] == pd.Timedelta(days=2)


@pytest.mark.parametrize("path", CRYPTO_3Y, ids=[p.name for p in CRYPTO_3Y])
def test_the_missing_day_is_the_one_the_readme_names(path: Path):
    index = pd.read_pickle(path).index
    missing = (index[-1] - ONE_DAY).date().isoformat()
    assert missing == ("2026-06-07" if path.name == "BTC-USD_3y.pkl" else "2026-06-08")
    assert missing in README


def test_the_two_eth_closes_for_the_last_day_are_the_ones_the_readme_quotes():
    short = pd.read_pickle(SNAPSHOTS / "ETH-USD_3y.pkl")["Close"]
    long = pd.read_pickle(SNAPSHOTS / "ETH-USD_10y.pkl")["Close"]
    last_day = short.index[-1]
    assert last_day == pd.Timestamp("2026-06-09")
    assert round(float(short.iloc[-1]), 2) == 1661.11
    assert round(float(long.loc[last_day]), 2) == 1637.71
    assert "1661.11 on 2026-06-09" in README
    assert "1637.71" in README
