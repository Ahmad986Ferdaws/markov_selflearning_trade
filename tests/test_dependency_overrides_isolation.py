"""FastAPI dependency overrides do not leak from one test into the next.

Several API test files set `app.dependency_overrides` on the module-level app
and never clear it, so any later test that relies on the real
get_settings_dep silently received another test's Settings and in-memory
database. tests/conftest.py now clears the overrides after every test. The
two tests below run in file order: the first leaves an override behind on
purpose, the second proves it is gone.
"""

from __future__ import annotations

from app.config import Settings


def test_a_test_that_leaves_an_override_behind():
    from app.dependencies import get_settings_dep
    from app.main import app

    app.dependency_overrides[get_settings_dep] = lambda: Settings(_env_file=None)

    assert get_settings_dep in app.dependency_overrides     # deliberately not cleaned up


def test_the_next_test_starts_with_no_dependency_overrides():
    from app.main import app

    assert app.dependency_overrides == {}
