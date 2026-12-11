"""Causal pairs signals with a dynamic hedge and two-state volatility filter."""

import argparse
from dataclasses import dataclass
import json

import numpy as np


@dataclass(frozen=True)
class Result:
    beta: np.ndarray
    innovation: np.ndarray
    probability_high_vol: np.ndarray
    exposure: np.ndarray


def prices(length=1500, seed=42):
    if length < 300:
        raise ValueError('At least 300 periods are required.')
    rng = np.random.default_rng(seed)
    x = 100 + np.cumsum(rng.normal(0, 0.30, length))
    # The warmup is a controlled constant-hedge period for initialization.
    beta = 1.15 + 0.10 * np.sin(np.maximum(np.arange(length)-250, 0) / 175)
    high_vol = ((np.arange(length) // 105) % 4 == 2).astype(float)
    spread = np.zeros(length)
    for t in range(1, length):
        spread[t] = 0.82 * spread[t-1] + rng.normal(0, 0.14 + 0.60 * high_vol[t])
    return x, 12 + beta * x + spread, beta, high_vol


def gaussian_density(obs, variances):
    log_density = -0.5 * (np.log(2 * np.pi * variances) + obs[:, None]**2 / variances)
    return np.exp(log_density - log_density.max(axis=1, keepdims=True))


def forward(emission, transition):
    posterior = np.empty_like(emission)
    scale = np.empty(len(emission))
    prior = np.array([0.5, 0.5])
    for row, density in enumerate(emission):
        raw = prior * density
        scale[row] = raw.sum()
        posterior[row] = raw / scale[row]
        prior = posterior[row] @ transition
    return posterior, scale


def fit_regimes(history, iterations=5):
    """Fit zero-mean emissions by scaled EM on historical observations only."""
    squared = history**2
    variance = np.maximum(np.quantile(squared, [0.35, 0.85]), 1e-7)
    transition = np.array([[0.96, 0.04], [0.12, 0.88]])
    for _ in range(iterations):
        emission = gaussian_density(history, variance)
        posterior, scale = forward(emission, transition)
        backward = np.ones_like(posterior)
        for i in range(len(history) - 2, -1, -1):
            backward[i] = transition @ (emission[i+1] * backward[i+1]) / scale[i+1]
        gamma = posterior * backward
        gamma /= gamma.sum(axis=1, keepdims=True)
        pairs = (posterior[:-1, :, None] * transition[None, :, :])
        pairs *= (emission[1:] * backward[1:])[:, None, :] / scale[1:, None, None]
        counts = pairs.sum(axis=0) + 1e-3
        transition = counts / counts.sum(axis=1, keepdims=True)
        variance = np.maximum((gamma.T @ squared) / gamma.sum(axis=0), 1e-7)
    order = np.argsort(variance)
    return variance[order], transition[np.ix_(order, order)]


def signal_path(x, y, warmup=250, refit_every=40, use_gate=True, dynamic=True):
    """Estimate at each close. Caller executes a one-session-lagged target."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) <= warmup or warmup < 30 or refit_every < 1:
        raise ValueError('Provide aligned one-dimensional prices and a valid warmup and refit schedule.')
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y)) and np.all(x>0) and np.all(y>0)):
        raise ValueError('Prices must be finite and positive.')
    beta = np.full(len(x), np.nan)
    residual = np.full(len(x), np.nan)
    volatility = np.full(len(x), 0.5)
    positions = np.zeros(len(x))
    design = np.c_[np.ones(len(x)), x]
    covariance = np.diag([0.20, 0.001])
    process = np.diag([1e-7, 1e-6])
    error_variance = 0.2**2
    theta = np.linalg.lstsq(design[:warmup], y[:warmup], rcond=None)[0]
    vol_observations = np.diff(np.log(y)) - np.diff(np.log(x))
    target = 0.0

    for t in range(warmup, len(x)):
        if (t-warmup) % refit_every == 0:
            first = max(0, t - 2*warmup)
            if not dynamic:
                theta = np.linalg.lstsq(design[first:t], y[first:t], rcond=None)[0]
                errors = y[first:t] - design[first:t] @ theta
                error_variance = max(float(np.var(errors)), 1e-7)
            if use_gate:
                history = vol_observations[first:t-1]
                variance, transition = fit_regimes(history)
                filtered, _ = forward(gaussian_density(history, variance), transition)
                prior = filtered[-1] @ transition
        h = design[t]
        forecast_cov = covariance + process if dynamic else np.zeros((2, 2))
        s = float(h @ forecast_cov @ h + error_variance)
        innovation = y[t] - float(h @ theta)
        z = innovation / np.sqrt(s)
        if use_gate:
            likelihood = gaussian_density(vol_observations[t-1:t], variance)[0]
            posterior = prior * likelihood
            posterior /= posterior.sum()
            prior = posterior @ transition
            volatility[t] = posterior[-1]
        if abs(z) < 0.35 or (use_gate and volatility[t] > 0.80):
            target = 0.0
        elif z > 1.2:
            target = -1.0
        elif z < -1.2:
            target = 1.0
        if dynamic:
            gain = forecast_cov @ h / s
            theta += gain * innovation
            contraction = np.eye(2) - np.outer(gain, h)
            covariance = contraction @ forecast_cov @ contraction.T + error_variance * np.outer(gain, gain)
        beta[t], residual[t], positions[t] = theta[1], z, target
    return Result(beta, residual, volatility, positions)


def target_weights(x, y, model, warmup):
    """Return the weights decided at each close that can complete a later holding period."""
    if not 0 <= warmup < len(x) - 2 or len(x) != len(y):
        raise ValueError("Provide at least one complete holding period after warmup.")
    decisions = slice(warmup, -2)
    holding_x, holding_y = np.asarray(x)[decisions], np.asarray(y)[decisions]
    hedge = model.beta[decisions] * holding_x
    denominator = holding_y + np.abs(hedge)
    return model.exposure[decisions, None] * np.column_stack((-hedge, holding_y)) / denominator[:, None]


def performance(net, turnover, periods_per_year):
    if np.any(net <= -1):
        raise ValueError("Nonpositive portfolio equity invalidates return and drawdown metrics.")
    wealth = np.r_[1.0, np.cumprod(1 + net)]
    drawdown = float(np.min(wealth / np.maximum.accumulate(wealth) - 1))
    ann = float(wealth[-1]**(periods_per_year/len(net)) - 1)
    sigma = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    downside = float(np.sqrt(np.mean(np.minimum(net, 0)**2)))
    return dict(net_return=float(wealth[-1]-1), sharpe=float(np.sqrt(periods_per_year)*np.mean(net)/sigma) if sigma else None,
                sortino=float(np.sqrt(periods_per_year)*np.mean(net)/downside) if downside else None,
                calmar=ann / -drawdown if drawdown else None, max_drawdown=drawdown,
                average_turnover=float(np.mean(turnover)), test_sessions=len(net))


def measure(x, y, model, warmup=250, commission_bps=2, half_spread_bps=3, borrow_rate=0.03, periods_per_year=252):
    """Hold next-session positions one period. Costs apply to both traded legs."""
    weights = target_weights(x, y, model, warmup)
    holdings = np.c_[x, y]
    next_returns = holdings[warmup+2:] / holdings[warmup+1:-1] - 1
    cost = (commission_bps + half_spread_bps) / 10000
    gross = np.sum(weights * next_returns, axis=1)
    turnover = np.sum(np.abs(np.diff(weights, axis=0, prepend=[[0, 0]])), axis=1)
    borrow = np.minimum(weights, 0).sum(axis=1) * borrow_rate / periods_per_year
    net = gross - cost * turnover + borrow
    net[-1] -= cost * np.abs(weights[-1]).sum()
    return performance(net, turnover, periods_per_year)


def study(seed):
    x, y, true_beta, _ = prices(seed=seed)
    full = signal_path(x, y)
    return {
        'data': 'synthetic_only', 'seed': seed, 'warmup': 250, 'refit_every': 40,
        'beta_rmse': float(np.sqrt(np.nanmean((full.beta-true_beta)**2))),
        'static_ols': measure(x, y, signal_path(x, y, use_gate=False, dynamic=False)),
        'kalman': measure(x, y, signal_path(x, y, use_gate=False)),
        'kalman_hmm': measure(x, y, full),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    print(json.dumps(study(parser.parse_args().seed), indent=2, allow_nan=False))
