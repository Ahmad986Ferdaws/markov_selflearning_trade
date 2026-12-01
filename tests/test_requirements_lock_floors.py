"""requirements.lock must satisfy the `>=` floors pyproject.toml declares.

SECURITY.md calls the lock the audited set a reproduction installs from.
Dependabot raises the floors in pyproject.toml every week but never edits a
file named requirements.lock, so the two drift apart silently: once a pin sits
below its floor, `pip install -r requirements.lock` followed by
`pip install -e .` cannot resolve. This reads both files as text and compares
them with `packaging` (already present: pytest depends on it). Nothing is
installed and no index is contacted.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

import app

ROOT = Path(app.__file__).resolve().parent.parent
LOCK = ROOT / "requirements.lock"
_PIN = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9][A-Za-z0-9.!+_-]*)")


def _normalise(name: str) -> str:
    """PEP 503: runs of '-', '_' and '.' are one '-', and case does not count."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked() -> dict[str, str]:
    """{normalised name: version} for every non-blank, non-comment line of the lock."""
    pins: dict[str, str] = {}
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _PIN.fullmatch(line)
        assert match, f"requirements.lock line is not name==version: {raw!r}"
        name = _normalise(match.group(1))
        assert name not in pins, f"requirements.lock pins {name} twice"
        pins[name] = match.group(2)
    return pins


def _declared() -> list[Requirement]:
    """[project].dependencies plus the `dev` extra, as written in pyproject.toml."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    specs = list(project["dependencies"]) + list(project["optional-dependencies"]["dev"])
    return [Requirement(spec) for spec in specs]


def test_name_normalisation_follows_pep_503():
    assert _normalise("pydantic_core") == "pydantic-core"
    assert _normalise("SQLAlchemy") == "sqlalchemy"
    assert _normalise("boolean.py") == "boolean-py"
    assert _normalise("typing__extensions") == "typing-extensions"


def test_every_lock_line_is_an_exact_pin_and_no_name_repeats():
    pins = _locked()
    assert len(pins) > 20, f"requirements.lock holds only {len(pins)} pins?"


def test_the_lock_says_how_it_was_produced():
    header = [line for line in LOCK.read_text(encoding="utf-8").splitlines() if line.startswith("#")]
    assert header, "requirements.lock has no '#' header"
    assert "pip freeze" in " ".join(header)
    assert "Python 3." in " ".join(header)


def test_every_declared_requirement_is_pinned_in_the_lock():
    pins = _locked()
    declared = _declared()
    assert len(declared) >= 16      # 13 runtime + 3 dev today; a parser that saw none proves nothing
    missing = sorted(req.name for req in declared if _normalise(req.name) not in pins)
    assert missing == [], f"declared in pyproject.toml but absent from requirements.lock: {missing}"


def test_every_locked_version_satisfies_its_pyproject_floor():
    pins = _locked()
    violations = [
        f"{req.name}=={pins[_normalise(req.name)]} violates '{req.specifier}'"
        for req in _declared()
        if _normalise(req.name) in pins
        and not req.specifier.contains(pins[_normalise(req.name)])
    ]
    assert violations == [], (
        "requirements.lock pins below the floors in pyproject.toml; regenerate it "
        f"(see the lock's header): {violations}"
    )
