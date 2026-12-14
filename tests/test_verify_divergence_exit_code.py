"""scripts/_verify_divergence.py exits 1 unless it reproduces docs/16.

The verifier exists to check docs/16's '0 divergences across all 5,425
held-out test predictions' and the early-BTC '164 test days ... exactly 1
divergence, on day 9', but main() only printed a table and always exited 0,
so a changed count could pass unnoticed. main() now returns 0 and prints
'REPRODUCED' when both match, else prints 'MISMATCH' naming what differed and
returns 1. These tests replace the data loader and the selection with canned
results, so no snapshot is read and the 20-asset study does not run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import scripts._verify_divergence as verifier


def _dummy_load(symbol, years):
    return pd.DataFrame({"Close": np.linspace(100.0, 110.0, 12)}), None


def _canned(per_asset: list[tuple[int, int]], early: tuple[int, int, list[int]]):
    results = [(20, 0.35, n, div, []) for n, div in per_asset]
    results.append((30, 0.35, *early))
    calls = iter(results)
    return lambda returns: next(calls)


def _matching_assets() -> list[tuple[int, int]]:
    n_assets = len(verifier.SYMS)
    total, _ = verifier.EXPECTED_TOTAL
    per = total // n_assets
    sizes = [per] * (n_assets - 1) + [total - per * (n_assets - 1)]
    return [(n, 0) for n in sizes]


def test_the_expected_counts_are_the_ones_docs16_states():
    assert verifier.EXPECTED_TOTAL == (5425, 0)
    assert verifier.EXPECTED_BTC_EARLY == (164, 1, [9])


def test_matching_counts_print_reproduced_and_return_zero(monkeypatch, capsys):
    monkeypatch.setattr(verifier, "load_or_fetch", _dummy_load)
    monkeypatch.setattr(verifier, "select_and_test",
                        _canned(_matching_assets(), (164, 1, [9])))

    assert verifier.main() == 0
    out = capsys.readouterr().out
    assert "REPRODUCED" in out
    assert "MISMATCH" not in out


def test_one_asset_with_a_divergence_prints_mismatch_and_returns_one(monkeypatch, capsys):
    assets = _matching_assets()
    assets[3] = (assets[3][0], 1)
    monkeypatch.setattr(verifier, "load_or_fetch", _dummy_load)
    monkeypatch.setattr(verifier, "select_and_test", _canned(assets, (164, 1, [9])))

    assert verifier.main() == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out
    assert "TOTAL n=5425 divergences=1" in out
    assert "REPRODUCED" not in out


def test_a_moved_btc_early_divergence_prints_mismatch_and_returns_one(monkeypatch, capsys):
    monkeypatch.setattr(verifier, "load_or_fetch", _dummy_load)
    monkeypatch.setattr(verifier, "select_and_test",
                        _canned(_matching_assets(), (164, 1, [10])))

    assert verifier.main() == 1
    out = capsys.readouterr().out
    assert "MISMATCH" in out
    assert "BTC-early" in out.split("MISMATCH", 1)[1]
