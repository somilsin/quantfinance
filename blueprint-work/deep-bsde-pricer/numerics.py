"""Finite differences and simulation benchmarks for option pricing."""

from math import exp, log, sqrt
from statistics import NormalDist

import numpy as np
from scipy.linalg import solve_banded


def analytical_call(spot=100., strike=100., rate=0.04, vol=0.20, expiry=1.):
    scale = vol * sqrt(expiry)
    d1 = (log(spot/strike) + (rate + vol**2/2)*expiry) / scale
    cdf = NormalDist().cdf
    return spot*cdf(d1)-strike*exp(-rate*expiry)*cdf(d1-scale)


def crank_nicolson_call(spot=100., strike=100., rate=0.04, vol=0.20, expiry=1.,
                        nodes=401, steps=250, upper_barrier=None):
    """Solve the 1D Black–Scholes log-price PDE backward from terminal payoff."""
    if min(spot, strike, vol, expiry) <= 0 or nodes < 5 or steps < 2:
        raise ValueError('Positive contract parameters and a nontrivial grid are required.')
    if upper_barrier is not None and spot >= upper_barrier:
        return 0.
    lower = min(spot, strike) * 0.08
    upper = upper_barrier if upper_barrier is not None else 5*max(spot, strike)
    log_grid = np.linspace(log(lower), log(upper), nodes)
    price_grid = np.exp(log_grid)
    dx, dt = log_grid[1]-log_grid[0], expiry/steps
    drift = rate-vol**2/2
    left = vol**2/(2*dx*dx) - drift/(2*dx)
    center = -vol**2/(dx*dx)-rate
    right = vol**2/(2*dx*dx) + drift/(2*dx)
    values = np.maximum(price_grid-strike, 0.)

    def boundary(tau):
        return 0. if upper_barrier is not None else max(upper-strike*exp(-rate*tau), 0.)

    values[-1] = boundary(0.)
    lhs = np.zeros((3, nodes-2))
    lhs[0, 1:] = -dt*right/2
    lhs[1, :] = 1-dt*center/2
    lhs[2, :-1] = -dt*left/2
    for n in range(steps):
        rhs = (1+dt*center/2)*values[1:-1] + dt*left/2*values[:-2] + dt*right/2*values[2:]
        edge = boundary((n+1)*dt)
        rhs[-1] += dt*right/2*edge
        values[1:-1] = solve_banded((1, 1), lhs, rhs, check_finite=False)
        values[-1] = edge
    return float(np.interp(log(spot), log_grid, values))


def basket_mc(dimension, pairs=40000, rate=0.04, vol=0.20, expiry=1., correlation=0.25, seed=115):
    """Discounted antithetic basket call estimates and pair-level error."""
    if dimension < 1 or pairs < 2:
        raise ValueError('Use a positive dimension and at least two antithetic pairs.')
    rng = np.random.default_rng(seed)
    vol = np.broadcast_to(np.asarray(vol, dtype=float), (dimension,))
    if not np.isfinite(vol).all() or np.any(vol < 0):
        raise ValueError("Volatility must be finite and nonnegative.")
    cov = np.full((dimension, dimension), correlation)
    np.fill_diagonal(cov, 1.)
    factor = np.linalg.cholesky(cov).T
    drift = (rate-0.5*vol**2)*expiry
    sum_payoff = sum_squared = 0.
    for start in range(0, pairs, 20000):
        shocks = rng.standard_normal((min(20000,pairs-start), dimension)) @ factor
        outcomes = []
        for sign in (1, -1):
            terminals = 100*np.exp(drift + sign*vol*sqrt(expiry)*shocks)
            outcomes.append(exp(-rate*expiry)*np.maximum(terminals.mean(axis=1)-100, 0.))
        pair_mean = (outcomes[0]+outcomes[1])/2
        sum_payoff += float(pair_mean.sum())
        sum_squared += float(pair_mean @ pair_mean)
    sample_var = max(0., (sum_squared - sum_payoff**2/pairs)/(pairs-1))
    return sum_payoff/pairs, sqrt(sample_var/pairs)


def heston_mc(pairs=20000, steps=100, expiry=1., rate=0.04, initial_variance=0.04,
              mean_variance=0.04, reversion=2.0, vol_of_vol=0.35, correlation=-0.65, seed=79):
    """Full-truncation Euler Heston simulation with a coupled GBM control."""
    if pairs < 4 or steps < 1 or min(initial_variance, expiry) <= 0 or min(mean_variance, reversion, vol_of_vol) < 0 or abs(correlation) > 1:
        raise ValueError('Invalid simulation controls.')
    rng = np.random.default_rng(seed)
    dt = expiry/steps
    variance = np.full((2, pairs), initial_variance, dtype=float)
    log_spot = np.full_like(variance, log(100))
    brownian = np.zeros_like(variance)
    for _ in range(steps):
        independent = rng.standard_normal((2, pairs))*sqrt(dt)
        dw_s = np.stack([independent[0], -independent[0]])
        mix = correlation*independent[0] + sqrt(1-correlation**2)*independent[1]
        dw_v = np.stack([mix, -mix])
        truncated = np.maximum(variance, 0.)
        root = np.sqrt(truncated)
        log_spot += (rate-truncated/2)*dt + root*dw_s
        variance += reversion*(mean_variance-truncated)*dt + vol_of_vol*root*dw_v
        brownian += dw_s
    discounts = exp(-rate*expiry)
    raw = discounts*np.maximum(np.exp(log_spot)-100, 0.).mean(axis=0)
    sigma = sqrt(initial_variance)
    control_terminal = 100*np.exp((rate-sigma*sigma/2)*expiry+sigma*brownian)
    control = discounts*np.maximum(control_terminal-100, 0.).mean(axis=0)
    theoretical = analytical_call(rate=rate, vol=sigma, expiry=expiry)
    split = max(2, int(pairs*0.2))
    if np.var(control[:split]) == 0:
        weight = 0.
    else:
        weight = np.cov(raw[:split], control[:split], ddof=1)[0, 1] / np.var(control[:split], ddof=1)
    estimated = raw[split:] - weight*(control[split:]-theoretical)
    return float(estimated.mean()), float(estimated.std(ddof=1)/sqrt(len(estimated)))
