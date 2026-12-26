"""`make site` binds to the loopback address and `make clean-media` deletes
only three file globs.

Two recipes were narrowed on purpose and nothing pinned either one:
`make site` once served design/ on every network interface, and
`make clean-media` once deleted the whole media/ folder, its README included.
Dropping `--bind 127.0.0.1` or widening the `rm` back to the folder left the
whole suite green. The Makefile is only read as text here, as in
tests/test_makefile_targets.py: nothing is ever executed.
"""

from __future__ import annotations

import re
from pathlib import Path

import app

ROOT = Path(app.__file__).resolve().parent.parent
MAKEFILE = (ROOT / "Makefile").read_text(encoding="utf-8")


def _recipe(target: str) -> list[str]:
    """The tab-indented recipe lines that follow the `<target>:` rule header."""
    match = re.search(rf"^{re.escape(target)}:[^\n]*\n((?:\t[^\n]*\n?)+)", MAKEFILE,
                      flags=re.MULTILINE)
    assert match, f"the Makefile has no {target}: rule with a recipe"
    return match.group(1).splitlines()


def test_make_site_serves_design_on_the_loopback_address_only():
    servers = [line for line in _recipe("site") if "http.server" in line]

    assert servers == ["\t@$(PY) -m http.server $(PORT) --bind 127.0.0.1 --directory design"]
    assert "0.0.0.0" not in MAKEFILE
    assert "localhost only" in (ROOT / "design" / "README.md").read_text(encoding="utf-8")


def test_make_clean_media_removes_only_the_three_rendered_file_globs():
    recipe = _recipe("clean-media")

    assert len(recipe) == 1
    [line] = recipe
    assert line.startswith("\t@rm -f media/*.png media/*.mp4 media/*.gif")
    assert "rm -r" not in line
    assert "-rf" not in line
    assert not {"media", "media/", "media/*"} & set(line.split())
    command = line.removeprefix("\t@rm -f").split("&&")[0].split()
    assert command == ["media/*.png", "media/*.mp4", "media/*.gif"]
    assert all(re.fullmatch(r"media/\*\.(png|mp4|gif)", token) for token in command)


def test_the_media_readme_the_old_recipe_deleted_is_still_there():
    assert (ROOT / "media" / "README.md").is_file()
