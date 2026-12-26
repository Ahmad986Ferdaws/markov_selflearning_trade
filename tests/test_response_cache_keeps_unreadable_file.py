"""An agent response cache that could not be loaded is kept aside, not overwritten.

When the file exists but cannot be parsed, ResponseCache starts empty, and the
next save() used to replace the file with that empty map. evaluate-cli saves on
every way out, so even a refused run or a --cache-only replay destroyed replies
that were already paid for. save() now moves the damaged file to
`<name>.unreadable` first. Offline: temporary files only, no provider.
"""

from __future__ import annotations

import json
import logging

from app.services.agent_policy import ResponseCache

LOGGER = "app.services.agent_policy"


def _damaged_cache(path) -> bytes:
    """Write a 40-entry cache with its last 3 characters cut; return the bytes."""
    whole = json.dumps({f"key-{i:02d}": f'{{"position": 0.{i:02d}}}' for i in range(40)},
                       indent=2, sort_keys=True)
    path.write_text(whole[:-3])
    return path.read_bytes()


def test_save_keeps_the_unreadable_file_aside_and_writes_a_fresh_cache(tmp_path, caplog):
    path = tmp_path / "ollama_model.json"
    damaged = _damaged_cache(path)
    kept = tmp_path / "ollama_model.json.unreadable"

    cache = ResponseCache(path)
    assert cache._d == {}
    assert not kept.exists()            # nothing moves until a save would overwrite it
    caplog.clear()                      # drop the load-time warning; only save() is under test
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        cache.save()

    assert kept.read_bytes() == damaged
    assert path.read_text() == "{}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ollama_model.json",
                                                          "ollama_model.json.unreadable"]
    [message] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert str(kept) in message


def test_a_second_save_does_not_touch_the_kept_file(tmp_path, caplog):
    path = tmp_path / "ollama_model.json"
    damaged = _damaged_cache(path)
    kept = tmp_path / "ollama_model.json.unreadable"

    cache = ResponseCache(path)
    cache.save()
    cache.get_or_call("k", lambda: "v")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        cache.save()

    assert kept.read_bytes() == damaged
    assert json.loads(path.read_text()) == {"k": "v"}
    assert caplog.records == []         # the kept-file warning is logged once


def test_a_valid_cache_and_a_missing_file_create_no_unreadable_sibling(tmp_path):
    valid = tmp_path / "valid.json"
    valid.write_text(json.dumps({"k": "v"}))
    ResponseCache(valid).save()
    ResponseCache(tmp_path / "absent.json").save()

    assert json.loads(valid.read_text()) == {"k": "v"}
    # an empty cache for a missing file is not written at all
    assert sorted(p.name for p in tmp_path.iterdir()) == ["valid.json"]
