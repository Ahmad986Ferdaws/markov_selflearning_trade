"""kalman.__version__ is the installed project's version, not a second number.

`app` and `kalman` ship in one distribution (pyproject.toml packages both), but
kalman/__init__.py hard-coded "0.1.0" while the project was at 0.4.1. The
comparison is against the installed metadata, not pyproject.toml, so an
editable install made before a version bump does not fail the test.
"""

from __future__ import annotations

import importlib
import importlib.metadata

import pytest

import kalman

DISTRIBUTION = "markov-selflearning-trade"


def test_kalman_version_is_the_installed_distribution_version():
    try:
        installed = importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        pytest.skip(f"{DISTRIBUTION} is not installed in this environment")
    assert kalman.__version__ == installed


def test_kalman_version_falls_back_to_unknown_when_not_installed(monkeypatch):
    before = kalman.__version__

    def not_installed(name):
        raise importlib.metadata.PackageNotFoundError(name)

    try:
        monkeypatch.setattr(importlib.metadata, "version", not_installed)
        importlib.reload(kalman)
        assert kalman.__version__ == "0+unknown"
    finally:
        monkeypatch.undo()
        importlib.reload(kalman)   # restore the real value for every later test
    assert kalman.__version__ == before


def test_kalman_version_is_no_longer_the_stale_hard_coded_number():
    assert kalman.__version__ != "0.1.0"
