"""`kalman-cli replay` exits 1 when batch and one-at-a-time replay disagree.

The command is documented as the executable check for mandatory criterion 3
and is chained with `&&` in docs/20's Reproduce block, but a DISAGREE used to
print and exit 0 like an AGREE.
"""

from __future__ import annotations

import pytest

from kalman import cli as kalman_cli


def test_replay_that_agrees_returns_normally(capsys):
    assert kalman_cli.main(["replay"]) is None
    out = capsys.readouterr().out
    assert "(AGREE)" in out
    assert "DISAGREE" not in out


def _shift_state(rec):
    rec.x_post = rec.x_post + 1e-6


def _nan_state(rec):
    rec.x_post = rec.x_post * float("nan")


def _shift_signal(rec):
    rec.z = rec.z + 1.0


def _double_covariance(rec):
    rec.P_post = rec.P_post * 2


@pytest.mark.parametrize("mutate", [_shift_state, _nan_state, _shift_signal, _double_covariance])
def test_replay_that_disagrees_prints_disagree_and_exits_1(monkeypatch, capsys, mutate):
    real_run_pair_filter = kalman_cli.run_pair_filter

    def mutated_batch(*args, **kwargs):
        records = real_run_pair_filter(*args, **kwargs)
        for rec in records:
            mutate(rec)
        return records

    monkeypatch.setattr(kalman_cli, "run_pair_filter", mutated_batch)
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["replay"])
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "(DISAGREE)" in out
    assert "(AGREE)" not in out
