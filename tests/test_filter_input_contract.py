import numpy as np
import pytest

from kalman.core import AdaptiveQ, PairFilter, TrendFilter


@pytest.mark.parametrize('factory', [PairFilter, TrendFilter])
@pytest.mark.parametrize('bad, message', [
    (np.nan, 'must be finite'), (np.inf, 'must be finite'),
    (True, 'must be a finite real number'), (1j, 'must be a finite real number')])
def test_nonfinite_or_nonreal_noise_rejected(factory, bad, message):
    with pytest.raises(ValueError, match=message):
        factory(bad, .01, .1)


@pytest.mark.parametrize('factory', [PairFilter, TrendFilter])
@pytest.mark.parametrize('kwargs, message', [
    ({'x0': [1.]}, 'x0 must be a real array of shape'),
    ({'x0': [np.nan, 0]}, 'non-finite value reached the filter: x0'),
    ({'x0': [1j, 0]}, 'x0 must be a real array of shape'),
    ({'P0': np.ones(2)}, 'P0 must be a real array of shape'),
    ({'P0': [[1, 2], [0, 1]]}, 'P0 must be symmetric'),
    ({'P0': [[1, 0], [0, -1]]}, 'positive semidefiniteness'),
    ({'P0': [[np.inf, 0], [0, 1]]}, 'non-finite value reached the filter: P0')])
def test_invalid_prior_rejected_at_construction(factory, kwargs, message):
    with pytest.raises(ValueError, match=message):
        factory(.01, .01, .1, **kwargs)


@pytest.mark.parametrize('kwargs, message', [
    ({'sigma_ref': np.nan}, 'sigma_ref must be finite'),
    ({'m_min': -1}, 'm_min must be positive'),
    ({'m_min': 3, 'm_max': 2}, 'm_min must not exceed m_max'),
    ({'gamma': np.inf}, 'gamma must be finite'),
    ({'window': 1}, 'window must be an integer >= 2'),
    ({'window': True}, 'window must be an integer >= 2')])
def test_invalid_adaptive_controls(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AdaptiveQ(**{'sigma_ref': .1, **kwargs})


@pytest.mark.parametrize('dt, message', [
    (np.nan, 'dt must be finite'), (np.inf, 'dt must be finite'),
    (0., 'dt must be positive'), (-1., 'dt must be positive'),
    (True, 'dt must be a finite real number')])
def test_rejected_dt_does_not_advance_filter(dt, message):
    f = TrendFilter(.01, .01, .1)
    with pytest.raises(ValueError, match=message):
        f.step(1., dt=dt)
    assert f.step(1.).t == 0


def test_valid_prior_is_owned_and_zero_psd_prior_allowed():
    x = np.array([1., 0.]); p = np.zeros((2, 2))
    f = PairFilter(.01, .01, .1, x0=x, P0=p)
    x[:] = np.nan; p[:] = np.nan
    assert np.isfinite(f.step(2., 2.).x_post).all()


def test_numpy_integer_adaptive_window_matches_python_window():
    native = AdaptiveQ(.1, window=3)
    grid = AdaptiveQ(.1, window=np.int64(3))
    assert grid.multiplier(np.array([.1, -.2, .1])) == native.multiplier(np.array([.1, -.2, .1]))
    assert type(grid.window) is int
