"""kalman-cli pairs / walkforward, executed through main() on the pinned snapshots.

tests/test_cli_args.py replaces the COMMANDS entries with lambdas, so the
bodies of pairs() and walkforward() were never run by the suite: the
train-half split (`len(pair) * 0.5`) and the report label (`f"{s1}/{s2}"`)
could both change unnoticed. `pairs` runs for real on the pinned SPY/QQQ
20-year snapshots (offline, read-only); `walkforward` has its engine and
report replaced, so only the wiring is checked. Only n= and fixed text are
pinned, never the floating-point diagnostics.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import kalman
from kalman import cli as kalman_cli
from kalman.ledger import LedgerConfig
from kalman.research import WalkForwardConfig

# statsmodels' adfuller deprecation is raised from kalman/pairs.py on every
# qualify_pair call; it is not what this file is about.
pytestmark = pytest.mark.filterwarnings("ignore:adfuller currently returns:FutureWarning")

ROOT = Path(kalman.__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _repo_root_as_cwd(monkeypatch):
    # the CLI reads the relative path data/snapshots
    monkeypatch.chdir(ROOT)


def test_pairs_qualifies_spy_qqq_on_the_train_half_of_the_pinned_snapshots(capsys):
    kalman_cli.main(["pairs"])
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "=== Pair qualification (TRAIN half only): SPY/QQQ ==="
    # 5029 aligned bars in the pinned 20-year snapshots; the train half is int(5029 * 0.5)
    assert lines[1].startswith("n=2514 ")
    assert out.endswith("(1 pair screened; diagnostics, not proof of profitability)\n")


def test_walkforward_passes_the_named_pair_and_default_configs_and_labels_the_report(
        monkeypatch, capsys):
    calls = []

    def recording_walk_forward(pair, wf, lcfg, **kwargs):
        calls.append((pair, wf, lcfg, kwargs))
        return {"sentinel": True}

    def fake_report(res, name, **kwargs):
        assert res == {"sentinel": True}
        return f"REPORT {name}"

    monkeypatch.setattr(kalman_cli, "walk_forward", recording_walk_forward)
    monkeypatch.setattr(kalman_cli, "format_report", fake_report)
    kalman_cli.main(["walkforward", "GLD", "TLT"])

    assert capsys.readouterr().out == "REPORT GLD/TLT\n"
    assert len(calls) == 1
    pair, wf, lcfg, kwargs = calls[0]
    assert (pair.name1, pair.name2) == ("GLD", "TLT")
    assert len(pair) > 0
    assert wf == WalkForwardConfig()
    assert lcfg == LedgerConfig()
    assert kwargs == {}
