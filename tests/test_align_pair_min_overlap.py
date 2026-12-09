"""kalman.data.align_pair validates min_overlap.

align_pair only compared len(intersection) < min_overlap, so min_overlap=0
(or -1) let two legs with disjoint calendars align to a 0-bar PairData, and
a non-integer such as 1.5 was accepted silently. min_overlap must now be an
int >= 1 (numpy integers accepted, bool refused).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalman.data import align_pair


def _leg(dates: list[str]) -> pd.DataFrame:
    px = np.linspace(100.0, 101.0, len(dates))
    return pd.DataFrame({"Open": px, "Close": px}, index=pd.DatetimeIndex(dates))


def test_disjoint_calendars_with_min_overlap_zero_are_rejected():
    a = _leg(["2024-01-02", "2024-01-03"])
    b = _leg(["2024-02-01", "2024-02-02"])
    with pytest.raises(ValueError, match=r"min_overlap must be an int >= 1, got 0"):
        align_pair(a, b, "A", "B", min_overlap=0)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_negative_fractional_and_bool_min_overlap_are_rejected(bad):
    a = _leg(["2024-01-02", "2024-01-03"])
    b = _leg(["2024-01-03", "2024-01-04"])
    with pytest.raises(ValueError, match="min_overlap must be an int >= 1"):
        align_pair(a, b, "A", "B", min_overlap=bad)


def test_min_overlap_one_with_one_shared_date_returns_one_bar():
    a = _leg(["2024-01-02", "2024-01-03"])
    b = _leg(["2024-01-03", "2024-01-04"])
    pair = align_pair(a, b, "A", "B", min_overlap=1)
    assert len(pair) == 1
    assert pair.index[0] == pd.Timestamp("2024-01-03")


def test_numpy_integer_min_overlap_is_accepted():
    a = _leg(["2024-01-02", "2024-01-03"])
    b = _leg(["2024-01-03", "2024-01-04"])
    assert len(align_pair(a, b, "A", "B", min_overlap=np.int64(1))) == 1
