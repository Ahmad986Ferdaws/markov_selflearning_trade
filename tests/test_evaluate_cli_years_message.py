"""evaluate-cli refuses a non-positive --years with its own message.

tests/test_cli_args.py asserts only exit status 2 for `--years 0`, and the
missing-pin check further down main() (app/cli/evaluate.py) exits 2 as well:
no data/snapshots/<symbol>_0y.pkl exists. So the `args.years < 1` check could
be removed without any test failing. The message tells the two refusals apart.

Offline: the invocation is refused before the data layer, which is replaced
by a function that fails the test if it is reached.
"""

from __future__ import annotations

import pytest

from app.cli import evaluate as evaluate_cli


@pytest.mark.parametrize("argv", [["--years", "0"], ["--years", "-1"]])
def test_a_non_positive_years_is_refused_with_the_years_message(argv, monkeypatch, capsys):
    reached = []

    def boom(*args, **kwargs):
        reached.append(args)
        raise AssertionError("load_or_fetch must not be reached for a bad --years")

    monkeypatch.setattr(evaluate_cli, "load_or_fetch", boom)

    with pytest.raises(SystemExit) as exc:
        evaluate_cli.main(argv)

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert captured.err == "evaluate-cli: --years must be a positive integer\n"
    assert captured.out == ""
    assert not reached
