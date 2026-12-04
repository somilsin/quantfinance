import numpy as np
import pytest

from research.portfolio_opt import METHODS, TradeLimits, backtest, net_returns, target_weights


@pytest.mark.parametrize("method", METHODS)
def test_fully_invested_portfolio_obeys_the_actual_L1_turnover_constraint(method):
    rng = np.random.default_rng(101)
    history = rng.normal(0, 0.02, (36, 10))
    previous = np.arange(1, 11) / 55
    limits = TradeLimits(0.12, 0.22)
    weights = target_weights(method, -np.arange(10), history, previous, limits, 4, 0.001, "scipy")
    assert np.min(weights) >= -1e-8
    assert np.max(weights) <= 0.22 + 1e-8
    assert np.sum(weights) == pytest.approx(1)
    assert np.abs(weights - previous).sum() <= 0.12 + 1e-8


def test_drift_and_cost_are_accounted_for():
    rng = np.random.default_rng(34)
    returns = rng.normal(0, 0.01, (50, 10))
    days = np.arange(35, 48)
    scores = rng.normal(size=(len(days), 10))
    config = {"risk_window": 24, "turnover_cap": 0.3, "weight_cap": 0.25, "top_k": 4, "alpha_scale": 0.001}
    weights, gross, turnover = backtest(scores, days, returns, config, "scipy", "Top-K")
    drifted = weights[:-1] * (1 + returns[days[1:]]) / (1 + gross[:-1, None])
    np.testing.assert_allclose(turnover[1:], np.abs(weights[1:] - drifted).sum(axis=1))
    np.testing.assert_allclose(gross, (weights * returns[days + 1]).sum(axis=1))
    assert np.all(net_returns(gross, turnover, 20) <= net_returns(gross, turnover, 5))
    np.testing.assert_allclose(net_returns(gross, turnover, 0), gross)
