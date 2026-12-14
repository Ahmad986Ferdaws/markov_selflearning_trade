"""effective_price refuses a side that is not exactly 'BUY' or 'SELL'.

app/services/guards.py priced every non-'BUY' string through its `else:`
branch, so 'HOLD', a lower-case 'buy' or an empty string came back as a SELL
fill (99.2 at price 100 with the default costs) instead of an error. The only
caller, ledger.apply_trade, passes 'BUY'/'SELL', whose prices are unchanged.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.services.guards import effective_price


@pytest.mark.parametrize("side", ["HOLD", "buy", "sell", "", " BUY"])
def test_an_unknown_side_is_refused_not_priced_as_a_sell(side):
    with pytest.raises(ValueError, match="side must be 'BUY' or 'SELL'"):
        effective_price(100.0, side, Settings(_env_file=None))


def test_the_error_names_the_side_it_got():
    with pytest.raises(ValueError, match=r"got 'buy'$"):
        effective_price(100.0, "buy", Settings(_env_file=None))


def test_buy_and_sell_still_price_with_the_default_costs():
    s = Settings(_env_file=None)
    buy_px, buy_fee = effective_price(100.0, "BUY", s)
    sell_px, sell_fee = effective_price(100.0, "SELL", s)
    assert (buy_px, buy_fee) == (pytest.approx(100.8), pytest.approx(0.8))
    assert (sell_px, sell_fee) == (pytest.approx(99.2), pytest.approx(0.8))
