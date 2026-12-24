"""Pins health_from_signal's half-window rule for the rolling z^2 gate.

The gate fires only once `window // 2` finite past values exist, however badly
they breach the limit. tests/test_health_series_gates.py pins the same rule in
health_series; this is the copy the walk-forward applies to every variant, and
requiring a full window there (`>= window`) passed the whole suite.
"""

from __future__ import annotations

import numpy as np

from kalman.research import health_from_signal


def test_default_window_first_fires_at_bar_twenty():
    z = np.full(60, 3.0)                              # z^2 = 9 > 2.5 on every bar
    healthy = health_from_signal(z, cusum_h=np.inf)   # isolate the z^2 gate
    # every past value breaches the limit, yet bars with fewer than 40 // 2 of them pass
    assert healthy[:20].all()
    assert not healthy[20:].any()
    assert int(np.flatnonzero(~healthy)[0]) == 20
    assert int((~healthy).sum()) == 40


def test_window_of_ten_first_fires_at_bar_five():
    z = np.full(60, 3.0)
    healthy = health_from_signal(z, window=10, cusum_h=np.inf)
    assert healthy[:5].all()
    assert not healthy[5:].any()
    assert int(np.flatnonzero(~healthy)[0]) == 5
    assert int((~healthy).sum()) == 55


def test_nan_bars_do_not_count_towards_the_half_window():
    z = np.full(80, 3.0)
    z[:30] = np.nan
    healthy = health_from_signal(z, window=40, cusum_h=np.inf)
    # twenty FINITE past values are needed: bars 30..49, so bar 50 is the first to fire
    assert healthy[:50].all()
    assert not healthy[50:].any()
    assert int(np.flatnonzero(~healthy)[0]) == 50
    assert int((~healthy).sum()) == 30
