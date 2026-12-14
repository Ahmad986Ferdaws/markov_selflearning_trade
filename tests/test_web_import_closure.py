"""The web app's import closure never loads the LLM agent or the Anthropic SDK.

tests/test_agent_invariants.py greps the TEXT of app/main.py and app/api/ for
"agent_policy", but the web surface reaches services transitively (api ->
runner -> agent, api -> comparison). An `import app.services.agent_policy`
added to runner.py or comparison.py would pass that grep and still put the
agent one call away from a public route. This test imports app.main in a fresh
interpreter and checks the modules that actually loaded.

A fresh interpreter is required: this test session has already imported
agent_policy and evaluation. Offline: the child process only imports.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
PROBE = (
    "import json, sys, app.main; "
    "print(json.dumps(sorted(m for m in sys.modules if m.startswith(('app.', 'anthropic')))))"
)


def test_importing_the_web_app_never_loads_the_agent_or_the_anthropic_sdk():
    proc = subprocess.run([sys.executable, "-c", PROBE], cwd=ROOT,
                          capture_output=True, text=True, check=False)

    assert proc.returncode == 0, proc.stderr
    loaded = json.loads(proc.stdout.strip().splitlines()[-1])
    assert "app.main" in loaded                       # the probe saw the web app
    assert "app.services.agent_policy" not in loaded
    assert "app.services.evaluation" not in loaded
    assert [m for m in loaded if m.startswith("anthropic")] == []
