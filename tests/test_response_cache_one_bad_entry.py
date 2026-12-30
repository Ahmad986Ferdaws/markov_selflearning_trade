"""One non-string reply makes the whole agent response cache unreadable.

ResponseCache refuses a file in which ANY entry is not a string mapped to a
string. The existing corruption test uses a file whose ONLY entry is bad, where
"any" and "all" agree, so loading a cache with one damaged entry among good
ones could have started to succeed unnoticed: the non-string value would then
be served as a reply and written back by the next save. This pins today's
all-or-nothing rule: the cache starts empty and the original file is kept
aside, byte for byte, on the first save.

Offline: temporary files only, no provider.
"""

from __future__ import annotations

import json
import logging

import pytest

from app.services.agent_policy import ResponseCache

LOGGER = "app.services.agent_policy"


@pytest.mark.parametrize("bad", [
    {"k2": 5},
    {"k2": None},
    {"k2": {"position": 1}},
    {"k2": ["0.5"]},
])
def test_one_non_string_reply_among_good_ones_discards_the_whole_cache(tmp_path, caplog, bad):
    path = tmp_path / "cache.json"
    original = json.dumps({"k1": '{"position": 0.5}', **bad, "k3": "0.3"})
    path.write_text(original)

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        cache = ResponseCache(path)

    assert cache._d == {}
    assert not cache.contains("k1")
    assert "response cache must map strings to strings" in caplog.text

    assert cache.get_or_call("new", lambda: "0.7") == "0.7"
    cache.save()

    kept = tmp_path / "cache.json.unreadable"
    assert kept.read_bytes() == original.encode()
    assert json.loads(path.read_text()) == {"new": "0.7"}
