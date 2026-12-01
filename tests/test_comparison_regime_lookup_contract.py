"""_build_regime_lookup computes one regime feature per distinct snapshot date.

app/services/comparison.py promises O(unique days) regime work and a
point-in-time replay: the feature for a date is computed once, as of the FIRST
snapshot seen for that date, and every later snapshot of the same date reuses
it. tests/test_legacy_regime_settings_wiring.py shows that k and mode change
the labels; nothing pinned the call count, the first-row timestamp or the
exact keyword set. regime_feature is replaced by a recorder, so no benchmark
history is needed and nothing is fetched.
"""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace

import pandas as pd

from app.config import Settings
from app.services import comparison
from app.services.regime import RegimeFeature


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        regime_window=7,
        regime_k=0.8,
        regime_mode="absolute",
        regime_bull_thresh=0.01,
        regime_bear_thresh=-0.03,
    )


def _record_regime_feature(monkeypatch):
    calls: list[tuple[object, dict]] = []
    feature = RegimeFeature(state="bull", p_next={"bull": 1.0, "sideways": 0.0, "bear": 0.0})

    def recorder(history, **kwargs):
        calls.append((history, kwargs))
        return feature

    monkeypatch.setattr(comparison, "regime_feature", recorder)
    return calls, feature


def test_one_regime_feature_per_date_computed_as_of_the_first_row_of_that_date(monkeypatch):
    calls, feature = _record_regime_feature(monkeypatch)
    history = pd.DataFrame({"Close": [1.0, 2.0, 3.0]})
    rows = [
        SimpleNamespace(created_at=datetime(2024, 1, 2, 9, 0)),
        SimpleNamespace(created_at=datetime(2024, 1, 2, 10, 0)),
        SimpleNamespace(created_at=datetime(2024, 1, 3, 9, 0)),
        SimpleNamespace(created_at=datetime(2024, 1, 2, 11, 0)),   # an already-seen date again
    ]

    lookup = comparison._build_regime_lookup(rows, history, _settings())

    assert set(lookup) == {date(2024, 1, 2), date(2024, 1, 3)}
    assert len(calls) == 2
    assert [kwargs["as_of"] for _, kwargs in calls] == [
        datetime(2024, 1, 2, 9, 0),
        datetime(2024, 1, 3, 9, 0),
    ]
    for (history_arg, kwargs), as_of in zip(
        calls, [datetime(2024, 1, 2, 9, 0), datetime(2024, 1, 3, 9, 0)], strict=True
    ):
        assert history_arg is history
        assert kwargs == {
            "window": 7,
            "k": 0.8,
            "mode": "absolute",
            "bull_thresh": 0.01,
            "bear_thresh": -0.03,
            "as_of": as_of,
        }
    assert all(value is feature for value in lookup.values())


def test_no_snapshots_gives_an_empty_lookup_and_no_regime_call(monkeypatch):
    calls, _ = _record_regime_feature(monkeypatch)

    lookup = comparison._build_regime_lookup([], pd.DataFrame({"Close": [1.0]}), _settings())

    assert lookup == {}
    assert calls == []
