"""kalman-cli demo / trend / replay, executed for real through main().

tests/test_cli_args.py replaces the COMMANDS entries with lambdas, so the
bodies of demo(), trend() and replay() were never run by the suite. All three
are seeded-synthetic: they read no file and write nothing. Only the stable
markers are pinned here, never the floating-point numbers.
"""

from __future__ import annotations

import pytest

from kalman import cli as kalman_cli


def test_demo_prints_both_synthetic_checks_and_the_not_empirical_note(capsys):
    kalman_cli.main(["demo"])
    out = capsys.readouterr().out
    assert "[synthetic drifting beta]" in out
    assert "[constant state] beta true=2.000" in out
    assert "(converged+stable)" in out
    assert "NOTE: synthetic correctness demo — not empirical performance." in out.splitlines()


def test_trend_prints_the_velocity_error_and_the_not_an_assumed_edge_caveat(capsys):
    kalman_cli.main(["trend"])
    out = capsys.readouterr().out
    assert "[trend] mean |velocity_hat - velocity_true| after warmup:" in out
    assert "not an assumed edge" in out


def test_replay_reports_that_batch_and_one_at_a_time_agree(capsys):
    kalman_cli.main(["replay"])
    out = capsys.readouterr().out
    assert "[replay]" in out
    assert "(AGREE)" in out
    assert "DISAGREE" not in out


def test_unknown_command_names_the_bad_choice_and_lists_the_real_ones(capsys):
    with pytest.raises(SystemExit):
        kalman_cli.main(["bogus"])
    err = capsys.readouterr().err
    assert "invalid choice: 'bogus'" in err
    assert "walkforward" in err


def test_trend_with_a_symbol_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        kalman_cli.main(["trend", "SPY"])
    assert exc.value.code == 2
    assert "takes no symbols" in capsys.readouterr().err
