"""The CI workflow keeps the properties the rest of the repository relies on.

Nothing read .github/workflows/ci.yml, so a change to the report's spacing, the
Makefile's lint paths or the supported Python versions was only noticed after a
push. The workflow, Makefile and pyproject.toml are read as text (no YAML parser):
the token stays read-only, steps run under bash (so ``cmd | tee`` fails when cmd
fails), CI lints what ``make lint`` lints, the receipt greps strings the report
really prints, the matrix equals the declared classifiers, checkouts do not keep
credentials, and the re-derivation and clean-tree checks still run.
"""

from __future__ import annotations

import re
from pathlib import Path

import app
from app.cli.evaluate import _parse_floats, _parse_ints
from app.config import get_settings
from app.services.data_cache import load_or_fetch
from app.services.evaluation import evaluate, format_daily_report

ROOT = Path(app.__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
MAKEFILE = ROOT / "Makefile"
PYPROJECT = ROOT / "pyproject.toml"


def _workflow_lines() -> list[str]:
    """The workflow without blank lines and without comment-only lines."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    return [line.rstrip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def _workflow() -> str:
    return "\n".join(_workflow_lines()) + "\n"


def _top_level_block(key: str) -> list[str]:
    """The indented lines under a top-level ``key:``, stripped."""
    lines = _workflow_lines()
    assert lines.count(f"{key}:") == 1, f"expected exactly one top-level {key}: block"
    block = []
    for line in lines[lines.index(f"{key}:") + 1 :]:
        if not line.startswith(" "):
            break
        block.append(line.strip())
    return block


def _make_lint_command() -> str:
    recipe = re.findall(r"^lint:\n((?:\t.*\n)+)", MAKEFILE.read_text(encoding="utf-8"), re.MULTILINE)
    assert len(recipe) == 1, "the Makefile has no single lint target"
    lines = recipe[0].splitlines()
    assert len(lines) == 1, f"the lint recipe is no longer one command: {lines}"
    prefix = "\t@$(PY) -m "
    assert lines[0].startswith(prefix), f"unexpected lint recipe: {lines[0]!r}"
    return lines[0][len(prefix) :]


def _pinned_report_text() -> str:
    """What ``python -m app.cli.evaluate`` prints for the pinned BTC-USD snapshot."""
    settings = get_settings()
    history, source = load_or_fetch(settings.regime_symbol, years=3)
    assert settings.regime_symbol == "BTC-USD"
    assert source.startswith("cache:"), "the pinned snapshot must be used, never a live pull"
    report = evaluate(
        history,
        symbol=settings.regime_symbol,
        train_frac=settings.eval_train_frac,
        grid_windows=_parse_ints(settings.eval_grid_windows),
        grid_k=_parse_floats(settings.eval_grid_k),
        fee_pct=settings.fee_pct,
        slippage_pct=settings.slippage_pct,
    )
    return format_daily_report(report)


def test_the_workflow_token_is_read_only():
    assert _top_level_block("permissions") == ["contents: read"]


def test_every_step_runs_under_bash():
    assert _top_level_block("defaults") == ["run:", "shell: bash"]
    assert "defaults:\n  run:\n    shell: bash\n" in _workflow()


def test_both_jobs_lint_exactly_what_make_lint_lints():
    commands = re.findall(r"^\s+run: (ruff check.*)$", _workflow(), re.MULTILINE)
    assert len(commands) == 2, f"expected a ruff step in both jobs, found {commands}"
    assert "ruff check" not in re.sub(r"^\s+run: ruff check.*$", "", _workflow(), flags=re.MULTILINE)
    for command in commands:
        assert command == _make_lint_command()


def test_the_receipt_greps_strings_the_pinned_report_prints():
    greps = re.findall(r'^\s+grep -q "([^"]+)" /tmp/eval\.out$', _workflow(), re.MULTILINE)
    assert len(greps) == 2, f"expected the two receipt greps, found {greps}"
    assert [text.split()[0] for text in greps] == ["Model", "Persistence"]
    report_lines = _pinned_report_text().splitlines()
    for text in greps:
        assert text.endswith(" hit-rate: 90.9%")
        assert sum(text in line for line in report_lines) == 1, f"the report does not print {text!r}"


def test_the_matrix_equals_the_python_classifiers():
    matrices = re.findall(r"^\s+python-version: \[(.*)\]$", _workflow(), re.MULTILINE)
    # both jobs: the locked set and the newest releases each run on every declared version
    assert len(matrices) == 2, f"expected a python-version matrix in both jobs, found {matrices}"
    classifiers = re.findall(
        r'^\s+"Programming Language :: Python :: (3\.\d+)",$', PYPROJECT.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert classifiers, "pyproject.toml lists no 3.x classifiers"
    for listed in matrices:
        matrix = [version.strip().strip('"') for version in listed.split(",")]
        assert matrix == classifiers
    # and no job pins one literal version beside its matrix
    assert 'python-version: "3.' not in _workflow()


def test_every_checkout_drops_its_credentials():
    lines = _workflow_lines()
    checkouts = [index for index, line in enumerate(lines) if line.strip().startswith("- uses: actions/checkout@")]
    assert len(checkouts) == sum("actions/checkout" in line for line in lines) >= 2
    for index in checkouts:
        following = [line.strip() for line in lines[index + 1 : index + 3]]
        assert following == ["with:", "persist-credentials: false"], f"checkout at line {index} keeps credentials"


def test_the_independent_rederivation_and_the_clean_tree_check_both_run():
    workflow = _workflow()
    assert re.search(r"^\s+run: python scripts/independent_rederivation\.py$", workflow, re.MULTILINE)
    assert re.search(r"^\s+git diff --exit-code$", workflow, re.MULTILINE)
