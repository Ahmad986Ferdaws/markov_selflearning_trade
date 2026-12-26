"""ResponseCache.save() writes nothing when the run added nothing to the cache.

evaluate-cli saves the agent's response cache on every way out, and save()
used to write the file every time. A --cache-only replay with no cache file
therefore left a new file holding "{}", and one run from a read-only cache
directory warned that "a re-run will pay for these replies again" although a
replay pays for nothing. The cache now remembers whether a reply was stored
since it was loaded or last saved, and save() returns early when none was.
An unreadable file is still moved aside and replaced on the first save
(tests/test_response_cache_keeps_unreadable_file.py).

Offline: temporary files and a counting fake provider.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from app.services import agent_policy
from app.services.agent_policy import ResponseCache, build_agent_policy
from app.services.evaluation import PolicyContext


class _Provider:
    id, model = "fake", "fake-1"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, system: str, user: str) -> str:
        self.calls += 1
        return '{"position": 0.5}'


def _refuse_to_write(*_args, **_kwargs):
    raise AssertionError("save() wrote a cache nothing was added to")


def test_an_empty_cache_for_a_missing_file_does_not_create_it(tmp_path):
    path = tmp_path / "absent.json"

    ResponseCache(path).save()

    assert list(tmp_path.iterdir()) == []


def test_a_loaded_cache_nothing_was_added_to_is_not_rewritten(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"k": "v"}))       # compact: a rewrite would re-indent it
    before = (path.read_bytes(), path.stat().st_mtime_ns)
    cache = ResponseCache(path)
    monkeypatch.setattr(agent_policy, "atomic_write_text", _refuse_to_write)

    cache.save()

    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_a_stored_reply_is_written_once_and_not_again(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    cache = ResponseCache(path)
    assert cache.get_or_call("k", lambda: "v") == "v"

    cache.save()

    assert json.loads(path.read_text()) == {"k": "v"}
    monkeypatch.setattr(agent_policy, "atomic_write_text", _refuse_to_write)
    cache.save()                                  # nothing new since the last save


def test_a_cache_hit_alone_does_not_mark_the_cache_as_changed(tmp_path, monkeypatch):
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"k": "v"}))
    cache = ResponseCache(path)
    monkeypatch.setattr(agent_policy, "atomic_write_text", _refuse_to_write)

    assert cache.get_or_call("k", lambda: "other") == "v"
    cache.save()

    assert cache.hits == 1 and cache.misses == 0
    assert path.read_text() == json.dumps({"k": "v"})


def test_a_failed_provider_call_stores_nothing_and_writes_nothing(tmp_path):
    path = tmp_path / "cache.json"
    cache = ResponseCache(path)

    def down() -> str:
        raise RuntimeError("refused")

    with pytest.raises(RuntimeError, match="refused"):
        cache.get_or_call("k", down)
    cache.save()

    assert not path.exists()


def test_a_cache_only_replay_on_an_empty_cache_leaves_no_file(tmp_path):
    path = tmp_path / "ollama_model.json"
    provider = _Provider()
    agent = build_agent_policy(provider, ResponseCache(path), cache_only=True)

    for day, state in enumerate(("bull", "bear", "sideways")):
        ctx = PolicyContext(state=state, prev_pos=0.3,
                            p_next=np.array([0.6, 0.3, 0.1]), day_index=day)
        assert agent(ctx) == 0.3
    agent.cache.save()

    assert provider.calls == 0
    assert agent.stats.cache_only_holds == 3
    assert list(tmp_path.iterdir()) == []
