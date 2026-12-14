import numpy as np
import pandas as pd
import pytest

from kalman.ledger import CostConfig, LedgerConfig, _target_shares, run_ledger
from kalman.strategy import Decision, Position


@pytest.mark.parametrize('beta', [0., -.5, .5, 2.])
def test_log_hedge_preserves_signed_elasticity_including_zero(beta):
    cfg = LedgerConfig(gross_target=10000.)
    s1, s2 = _target_shares(Position.LONG_RESIDUAL, beta, 100., 50., cfg)
    assert s2 * 50 == pytest.approx(-beta * s1 * 100)
    assert abs(s1 * 100) + abs(s2 * 50) == pytest.approx(10000.)


@pytest.mark.parametrize('kwargs, message', [
    ({'commission_bps': -1}, 'commission_bps must be finite and nonnegative'),
    ({'borrow_bps_pa': np.nan}, 'borrow_bps_pa must be finite and nonnegative'),
    ({'slippage_bps': np.inf}, 'slippage_bps must be finite and nonnegative'),
    ({'bars_per_year': 0}, 'bars_per_year must be a positive integer'),
    ({'bars_per_year': True}, 'bars_per_year must be a positive integer')])
def test_invalid_costs_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        CostConfig(**kwargs)


@pytest.mark.parametrize('kwargs, message', [
    ({'capital': 0}, 'capital must be finite and positive'),
    ({'gross_target': np.nan}, 'gross_target must be finite and nonnegative'),
    ({'max_gross': -1}, 'max_gross must be finite and positive'),
    ({'rehedge_threshold': -1}, 'rehedge_threshold must be finite and nonnegative'),
    ({'price_model': 'log'}, 'price_model and hedge_mode must use their enum values'),
    ({'costs': {'commission_bps': 1}}, 'costs must be CostConfig'),
    ({'capital': 10**400}, 'capital must be finite and positive')])
def test_invalid_ledger_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        LedgerConfig(**kwargs)


@pytest.mark.parametrize('kind, message', [
    ('nan-close', 'close1 cannot support finite positive close accounting'),
    ('zero-close', 'close1 cannot support finite positive close accounting'),
    ('bad-beta', 'betas must be finite'), ('inf-beta', 'betas must be finite'),
    ('empty', 'no bars to account')])
def test_undefined_accounting_rejected(kind, message):
    idx = pd.date_range('2020-01-01', periods=3)
    prices = np.full(3, 100.)
    c = prices.copy(); b = np.ones(3)
    if kind == 'nan-close': c[1] = np.nan
    if kind == 'zero-close': c[1] = 0
    if kind == 'bad-beta': b[0] = np.nan
    if kind == 'inf-beta': b[2] = -np.inf
    if kind == 'empty': idx = idx[:0]; prices = prices[:0]; c = c[:0]; b = b[:0]
    decisions = [Decision(t, Position.LONG_RESIDUAL, 'test') for t in range(len(idx))]
    with pytest.raises(ValueError, match=message):
        run_ledger(idx, prices, prices, c, prices, decisions, b, LedgerConfig())


@pytest.mark.parametrize('kind, message', [
    ('long-betas', 'input lengths misaligned'),
    ('reversed-index', 'timestamps must be unique and chronological'),
    ('int-target', 'decisions must have Position targets'),
    ('str-target', 'decisions must have Position targets'),
    ('inf-open2', 'open2 contains infinite fill prices'),
    ('text-open1', 'open1 must be a real one-dimensional array'),
    ('2d-open1', 'open1 must be a real one-dimensional array'),
    ('object-close2', 'close2 must be a real one-dimensional array')])
def test_run_ledger_refuses_malformed_inputs_by_message(kind, message):
    idx = pd.date_range('2020-01-01', periods=3)
    prices = np.full(3, 100.)
    o2 = prices.copy(); b = np.ones(3)
    o1 = prices; c2 = prices
    target = Position.LONG_RESIDUAL
    if kind == 'long-betas': b = np.ones(4)
    if kind == 'reversed-index': idx = idx[::-1]
    if kind == 'int-target': target = 1
    if kind == 'str-target': target = 'LONG'
    if kind == 'inf-open2': o2[1] = np.inf
    if kind == 'text-open1': o1 = np.array(['100'] * 3)
    if kind == '2d-open1': o1 = prices.reshape(3, 1)
    if kind == 'object-close2': c2 = np.array([100.] * 3, dtype=object)
    decisions = [Decision(t, target, 'test') for t in range(3)]
    with pytest.raises(ValueError, match=message):
        run_ledger(idx, o1, o2, prices, c2, decisions, b, LedgerConfig())


@pytest.mark.parametrize('bad_open', [0., -1., np.nan])
def test_unfillable_open_misses_the_fill_and_retries_at_the_next_bar(bad_open):
    idx = pd.date_range('2020-01-01', periods=4)
    prices = np.full(4, 100.)
    o2 = prices.copy(); o2[1] = bad_open
    decisions = [Decision(t, Position.LONG_RESIDUAL, 'test') for t in range(4)]
    led = run_ledger(idx, prices, o2, prices, prices, decisions, np.ones(4), LedgerConfig())
    # the entry signalled at bar 0 cannot fill at bar 1's open...
    assert led['turnover'].iloc[1] == 0 and pd.isna(led['exec_ts'].iloc[1])
    assert led['s1'].iloc[1] == 0 and led['s2'].iloc[1] == 0
    # ...so it fills at bar 2's, stamped with bar 2
    assert led['turnover'].iloc[2] > 0 and led['exec_ts'].iloc[2] == idx[2]
    assert led['turnover'].tolist() == [0, 0, 100000, 0]
