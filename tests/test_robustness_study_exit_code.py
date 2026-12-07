"""scripts/robustness_study.py must not exit 0 after a failed asset.

`run_one` turns every exception into an error row, and `main()` used to return
None behind a bare `main()` call, so `make robust` exited 0 even when all 20
assets failed (offline with a snapshot missing, say) after it had overwritten
results/robustness/summary.json with `n_assets: 0`. A failed sub-period was
quieter still: it is dropped from `temporal` and counted nowhere. `main()` now
returns 1 in both cases and names what failed; the JSON it writes is unchanged.

`study.OUT` is pointed at tmp_path before every call, so the committed records
under results/robustness/ are never touched, and `load_or_fetch` is replaced,
so no snapshot is read and no network is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import scripts.robustness_study as study


def _synthetic_history(periods: int = 800) -> pd.DataFrame:
    """Alternating up/down drift, long enough that each half can be evaluated."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=periods, freq="D")
    drift = np.where((np.arange(periods) // 50) % 2 == 0, 0.015, -0.015)
    closes = 100 * np.cumprod(1 + drift + rng.normal(0, 0.012, periods))
    return pd.DataFrame({"Close": closes}, index=idx)


def _point_the_study_at(monkeypatch, out: Path, symbols: list[str], load) -> None:
    monkeypatch.setattr(study, "OUT", out)
    monkeypatch.setattr(study, "SYMBOLS", symbols)
    monkeypatch.setattr(study, "load_or_fetch", load)


def _unavailable(symbol, years):
    raise RuntimeError(f"no snapshot for {symbol} and the network is off")


def test_main_returns_one_and_names_the_assets_when_every_fetch_fails(tmp_path, monkeypatch, capsys):
    out = tmp_path / "robustness"
    _point_the_study_at(monkeypatch, out, ["AAA", "BBB"], _unavailable)

    assert study.main() == 1

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"]["n_failed"] == 2
    assert summary["aggregate"]["n_assets"] == 0
    assert summary["temporal"] == []
    assert [row["symbol"] for row in summary["assets"]] == ["AAA", "BBB"]
    assert all("error" in row for row in summary["assets"])
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("[FAILED] 6 run(s)")
    for name in ("AAA", "BBB", "BTC-USD:early", "BTC-USD:late", "SPY:early", "SPY:late"):
        assert name in last


def test_main_returns_zero_when_every_asset_and_sub_period_produces_a_row(tmp_path, monkeypatch, capsys):
    out = tmp_path / "robustness"
    history = _synthetic_history()
    _point_the_study_at(monkeypatch, out, ["AAA", "BBB"], lambda symbol, years: (history, None))

    assert study.main() == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"]["n_failed"] == 0
    assert summary["aggregate"]["n_assets"] == 2
    assert [row["symbol"] for row in summary["temporal"]] == [
        "BTC-USD:early", "BTC-USD:late", "SPY:early", "SPY:late",
    ]
    assert "[FAILED]" not in capsys.readouterr().out


def test_a_failed_sub_period_alone_is_enough_to_return_one(tmp_path, monkeypatch, capsys):
    out = tmp_path / "robustness"
    history = _synthetic_history()

    def spy_is_missing(symbol, years):
        if symbol == "SPY":
            raise RuntimeError("no snapshot for SPY")
        return history, None

    _point_the_study_at(monkeypatch, out, ["AAA", "BBB"], spy_is_missing)

    assert study.main() == 1

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregate"]["n_failed"] == 0          # no asset failed: the old exit path saw nothing
    assert len(summary["temporal"]) == 2
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last == "[FAILED] 2 run(s) produced no row: SPY:early, SPY:late"


def test_the_script_hands_main_s_status_to_the_interpreter():
    source = Path(study.__file__).read_text(encoding="utf-8")
    assert source.rstrip().endswith('if __name__ == "__main__":\n    raise SystemExit(main(sys.argv[1:]))')
