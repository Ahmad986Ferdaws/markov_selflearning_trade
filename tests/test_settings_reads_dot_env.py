"""Settings reads `.env` from the working directory.

tests/conftest.py switches env_file off for every in-process test, and every
test builds Settings(_env_file=None) or patches get_settings, so dropping
`env_file=".env"` from app/config.py left the suite green while the file the
README tells the user to create (`cp .env.example .env`) was silently
ignored. These probes run get_settings() in a child interpreter whose cwd is
a temporary directory; no .env is ever written in the repository.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import app
from app.config import Settings

ROOT = Path(app.__file__).resolve().parent.parent
PROBE = ("from app.config import get_settings; s = get_settings(); "
         "print(s.regime_window, s.fee_pct, s.allow_legacy_agent_api, repr(s.anthropic_model))")
DOT_ENV = "REGIME_WINDOW=33\nFEE_PCT=0.25\nANTHROPIC_MODEL=\n"


def _probe(cwd: Path, **exported: str) -> str:
    """Print four settings from a child whose only settings come from cwd/.env and `exported`."""
    env = {name: value for name, value in os.environ.items()
           if name.lower() not in Settings.model_fields}
    env["PYTHONPATH"] = str(ROOT)
    env.update(exported)
    done = subprocess.run([sys.executable, "-c", PROBE], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_values_in_dot_env_are_loaded_and_a_blank_one_keeps_the_default(tmp_path):
    (tmp_path / ".env").write_text(DOT_ENV, encoding="utf-8")
    assert _probe(tmp_path) == "33 0.25 False 'claude-sonnet-4-20250514'"


def test_an_exported_variable_outranks_the_file(tmp_path):
    (tmp_path / ".env").write_text(DOT_ENV, encoding="utf-8")
    assert _probe(tmp_path, REGIME_WINDOW="44") == "44 0.25 False 'claude-sonnet-4-20250514'"


def test_without_a_dot_env_the_code_defaults_apply(tmp_path):
    assert _probe(tmp_path) == "20 0.3 False 'claude-sonnet-4-20250514'"
