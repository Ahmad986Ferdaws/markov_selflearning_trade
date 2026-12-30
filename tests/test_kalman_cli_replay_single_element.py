"""`kalman-cli replay` fails on ONE differing element at ONE bar.

replay is the executable check of the "batch == one-at-a-time" criterion that
docs/20 chains with `&&`. The existing exit test (tests/test_kalman_cli_replay_exit.py)
shifts the whole state vector, doubles the whole covariance, and does so at
every bar, so a comparison that only noticed an all-elements disagreement
(an inner minimum instead of a maximum) or only the last bar's passed it.
Here exactly one record of the batch differs, in exactly one element.
"""

from __future__ import annotations

import pytest

from kalman import cli as kalman_cli

BATCH_LENGTH = 400


def _shift_alpha_only(rec):
    x = rec.x_post.copy()
    x[1] += 1e-6
    rec.x_post = x


def _shift_beta_only(rec):
    x = rec.x_post.copy()
    x[0] += 1e-6
    rec.x_post = x


def _double_one_covariance_element(rec):
    P = rec.P_post.copy()
    P[1, 1] *= 2
    rec.P_post = P


@pytest.mark.parametrize("bar", [0, 200, 399])
@pytest.mark.parametrize(
    "mutate", [_shift_alpha_only, _shift_beta_only, _double_one_covariance_element])
def test_one_element_differing_at_one_bar_prints_disagree_and_exits_1(
        monkeypatch, capsys, mutate, bar):
    real_run_pair_filter = kalman_cli.run_pair_filter
    lengths: list[int] = []

    def batch_with_one_changed_record(*args, **kwargs):
        records = real_run_pair_filter(*args, **kwargs)
        lengths.append(len(records))
        mutate(records[bar])
        return records

    monkeypatch.setattr(kalman_cli, "run_pair_filter", batch_with_one_changed_record)
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["replay"])

    assert exc.value.code == 1
    assert lengths == [BATCH_LENGTH]
    out = capsys.readouterr().out
    assert "(DISAGREE)" in out
    assert "(AGREE)" not in out
