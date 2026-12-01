"""scripts/long_history_study.py must not exit 0 after a failed asset.

This is the script behind the 20-year claim. `run_one` turns any exception
into an error row and `main()` used to return None behind a bare `main()`
call, so the process exited 0 after writing a summary.json whose
`total_predictions` silently covered fewer than eight assets. `main()` now
returns 1 and names the failed symbols; the JSON it writes is unchanged.

`study.OUT` is pointed at tmp_path before every call, so the committed records
under results/long_history/ are never touched, and `load_or_fetch` is
replaced, so no snapshot is read and no network is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.long_history_study as study


def _synthetic_history(periods: int = 600) -> pd.DataFrame:
    """Alternating up/down drift, so all three regimes occur."""
    rng = np.random.default_rng(11)
    idx = pd.date_range("2020-01-01", periods=periods, freq="D")
    drift = np.where((np.arange(periods) // 50) % 2 == 0, 0.015, -0.015)
    closes = 100 * np.cumprod(1 + drift + rng.normal(0, 0.012, periods))
    return pd.DataFrame({"Close": closes}, index=idx)


def _point_the_study_at(monkeypatch, out: Path, symbols: list[tuple[str, int]], load) -> None:
    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "SYMBOLS", symbols)
    monkeypatch.setattr(study, "load_or_fetch", load)


def _unavailable(symbol, years):
    raise RuntimeError(f"no snapshot for {symbol} and the network is off")


def test_main_returns_one_and_names_the_asset_when_its_fetch_fails(tmp_path, monkeypatch, capsys):
    out = tmp_path / "long_history"
    _point_the_study_at(monkeypatch, out, [("AAA", 3)], _unavailable)

    assert study.main() == 1

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"]["n_failed"] == 1
    assert summary["aggregate"]["n_assets"] == 0
    assert summary["aggregate"]["total_predictions"] == 0
    assert summary["assets"][0]["symbol"] == "AAA"
    assert "network is off" in summary["assets"][0]["error"]
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "[FAILED] 1 asset(s) produced no row: AAA"


def test_main_returns_zero_when_every_asset_produces_a_row(tmp_path, monkeypatch, capsys):
    out = tmp_path / "long_history"
    history = _synthetic_history()
    _point_the_study_at(monkeypatch, out, [("AAA", 3), ("BBB", 5)], lambda symbol, years: (history, None))

    assert study.main() == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"]["n_failed"] == 0
    assert summary["aggregate"]["n_assets"] == 2
    assert summary["aggregate"]["total_predictions"] > 0
    assert "[FAILED]" not in capsys.readouterr().out


def test_one_failure_among_good_assets_still_returns_one(tmp_path, monkeypatch, capsys):
    out = tmp_path / "long_history"
    history = _synthetic_history()

    def bbb_is_missing(symbol, years):
        if symbol == "BBB":
            raise RuntimeError("no snapshot for BBB")
        return history, None

    _point_the_study_at(monkeypatch, out, [("AAA", 3), ("BBB", 5)], bbb_is_missing)

    assert study.main() == 1

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (summary["aggregate"]["n_assets"], summary["aggregate"]["n_failed"]) == (1, 1)
    assert capsys.readouterr().out.strip().splitlines()[-1] == "[FAILED] 1 asset(s) produced no row: BBB"


def test_the_script_hands_main_s_status_to_the_interpreter():
    source = Path(study.__file__).read_text(encoding="utf-8")
    assert source.rstrip().endswith('if __name__ == "__main__":\n    raise SystemExit(main(sys.argv[1:]))')
