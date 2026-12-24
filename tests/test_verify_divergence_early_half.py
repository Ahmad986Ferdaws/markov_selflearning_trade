"""Pins two details of scripts/_verify_divergence.main() that canned results hid.

The 'BTC-early' check must run on the FIRST half of the BTC history, and a
changed prediction total is a mismatch even with zero divergences. Two mutants
passed the suite: `early = hist.iloc[mid:]` (the early check silently run on
the late half) and a total check that compared only the divergence count.
tests/test_verify_divergence_exit_code.py cans select_and_test without looking
at its argument and only varies the divergence count.

The loader and the selection are replaced, so no snapshot is read and the
20-asset study does not run.
"""

from __future__ import annotations

import pandas as pd
import pytest

import scripts._verify_divergence as verifier

# eleven closes whose day-on-day returns are all different
CLOSES = [100.0, 101.0, 103.0, 106.0, 110.0, 115.0, 121.0, 128.0, 136.0, 145.0, 155.0]


def _load(symbol, **kwargs):
    idx = pd.date_range("2024-01-01", periods=len(CLOSES), freq="D")
    return pd.DataFrame({"Close": CLOSES}, index=idx), None


def _recorder(total_n: int):
    """A select_and_test stand-in: one canned row per asset summing to total_n
    with no divergence, then the BTC-early row docs/16 states."""
    n_assets = len(verifier.SYMS)
    per = total_n // n_assets
    sizes = [per] * (n_assets - 1) + [total_n - per * (n_assets - 1)]
    results = [(20, 0.35, n, 0, []) for n in sizes]
    early_n, early_div, early_days = verifier.EXPECTED_BTC_EARLY
    results.append((30, 0.35, early_n, early_div, list(early_days)))
    seen = []

    def select_and_test(returns, **kwargs):
        seen.append(returns)
        return results[len(seen) - 1]

    return select_and_test, seen


def test_the_btc_early_check_receives_the_returns_of_the_first_half(monkeypatch, capsys):
    select_and_test, seen = _recorder(verifier.EXPECTED_TOTAL[0])
    monkeypatch.setattr(verifier, "load_or_fetch", _load)
    monkeypatch.setattr(verifier, "select_and_test", select_and_test)

    assert verifier.main() == 0

    assert len(seen) == len(verifier.SYMS) + 1
    # each asset is scored on the returns of its whole history
    assert len(seen[0]) == 10
    # the last call is the BTC-early check: closes[:5] of 11, i.e. four returns
    early = seen[-1]
    assert list(early) == pytest.approx([0.01, 2 / 101, 3 / 103, 4 / 106])
    assert list(early.index) == list(pd.date_range("2024-01-02", periods=4, freq="D"))
    assert "REPRODUCED" in capsys.readouterr().out


def test_a_changed_prediction_total_is_a_mismatch_even_with_zero_divergences(monkeypatch, capsys):
    select_and_test, _ = _recorder(5424)
    monkeypatch.setattr(verifier, "load_or_fetch", _load)
    monkeypatch.setattr(verifier, "select_and_test", select_and_test)

    assert verifier.main() == 1

    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1] == (
        "MISMATCH: TOTAL n=5424 divergences=0, docs/16 says n=5425 divergences=0")
    assert "REPRODUCED" not in out
