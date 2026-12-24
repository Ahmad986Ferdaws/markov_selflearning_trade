"""The first agent-cache save on a fresh clone creates its git-ignored directory.

data/agent_cache/ is git-ignored and absent from a clone, and ResponseCache.save
relies on atomic_write_text to create it. Every other cache test saves straight
into tmp_path, so deleting that mkdir passed the whole suite while the first
`evaluate-cli --provider ...` on a fresh clone would have raised
FileNotFoundError after the paid run instead of keeping its replies.
Offline: temporary directories only, no provider.
"""

from __future__ import annotations

import json

from app.services.agent_policy import ResponseCache
from app.services.data_cache import atomic_write_text


def test_the_first_save_creates_the_missing_cache_directory_and_round_trips(tmp_path):
    directory = tmp_path / "data" / "agent_cache"
    path = directory / "fake_fake-1.json"
    assert not (tmp_path / "data").exists()

    cache = ResponseCache(path)
    assert cache.get_or_call("key", lambda: '{"position": 0.5}') == '{"position": 0.5}'
    cache.save()

    assert json.loads(path.read_text()) == {"key": '{"position": 0.5}'}
    assert list(directory.iterdir()) == [path]          # no temporary file left beside it
    reloaded = ResponseCache(path)
    assert reloaded.contains("key")
    assert reloaded._d == {"key": '{"position": 0.5}'}


def test_atomic_write_text_creates_every_missing_parent_and_returns_the_path(tmp_path):
    path = tmp_path / "a" / "b" / "c.txt"

    assert atomic_write_text(path, "x") == path

    assert path.read_text() == "x"
    assert list((tmp_path / "a").iterdir()) == [tmp_path / "a" / "b"]
    assert list((tmp_path / "a" / "b").iterdir()) == [path]
