"""Long-only portfolio weights with exact portfolio-level L1 trade bounds."""
from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import Bounds, LinearConstraint, linprog, minimize
from scipy.spatial.distance import squareform


@dataclass(frozen=True)
class TradeLimits:
    turnover: float
    max_weight: float


class WeightConstraints:
    def __init__(self, previous, limits):
        self.previous = previous
        self.limits = limits
        self.assets = n = len(previous)
        eye = np.eye(n)
        self.matrix = np.vstack((
            np.hstack((eye, -eye)), np.hstack((-eye, -eye)),
            np.r_[np.zeros(n), np.ones(n)],
        ))
        self.upper = np.r_[previous, -previous, limits.turnover]
        self.budget = np.r_[np.ones(n), np.zeros(n)][None, :]

    def validate(self, weights):
        tolerance = 2e-7
        if (
            not np.isfinite(weights).all()
            or np.any(weights < -tolerance)
            or np.any(weights > self.limits.max_weight + tolerance)
            or abs(weights.sum() - 1) > tolerance
            or np.abs(weights - self.previous).sum() > self.limits.turnover + tolerance
        ):
            raise RuntimeError("Portfolio solver produced infeasible weights.")
        return weights

    def quadratic(self, quadratic, linear):
        n = self.assets
        constraints = (
            LinearConstraint(self.matrix, -np.inf, self.upper),
            LinearConstraint(self.budget, 1, 1),
        )
        bounds = Bounds(np.zeros(2 * n), np.r_[np.full(n, self.limits.max_weight), np.full(n, 2)])
        # Scaling keeps objectives in a numerically useful range for SLSQP.
        scale = max(np.max(np.abs(quadratic)), np.max(np.abs(linear)), 1e-12)
        quadratic, linear = quadratic / scale, linear / scale

        def objective(x):
            weights = x[:n]
            return weights @ quadratic @ weights / 2 + linear @ weights

        def gradient(x):
            return np.r_[quadratic @ x[:n] + linear, np.zeros(n)]

        result = minimize(
            objective, np.r_[self.previous, np.zeros(n)], jac=gradient,
            method="SLSQP", bounds=bounds, constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 300},
        )
        if not result.success:
            raise RuntimeError(f"Quadratic portfolio solve failed: {result.message}")
        return self.validate(result.x[:n])

    def project(self, target):
        return self.quadratic(np.eye(self.assets), -target)


def shrink_covariance(history):
    covariance = np.cov(history, rowvar=False)
    return 0.85 * covariance + 0.15 * np.diag(np.maximum(np.diag(covariance), 1e-10))


def conditional_drawdown(alpha, history, constraints, risk_aversion=0.10, tail=0.10):
    """Optimize linear, uncompounded CDaR with a running peak starting at zero."""
    n, periods = constraints.assets, len(history)
    # x = weights, absolute trades, path peaks, drawdown quantile, tail excesses.
    peak = np.eye(periods)
    lead = peak - np.eye(periods, k=-1)
    cumulative = history.cumsum(axis=0)
    trading = np.pad(constraints.matrix, ((0, 0), (0, 2 * periods + 1)))
    peak_cumulative = np.hstack((cumulative, np.zeros((periods, n)), -peak, np.zeros((periods, periods + 1))))
    peak_monotone = np.hstack((np.zeros((periods, 2 * n)), -lead, np.zeros((periods, periods + 1))))
    tail_excess = np.hstack((-cumulative, np.zeros((periods, n)), peak, -np.ones((periods, 1)), -peak))
    objective = np.r_[-alpha, np.zeros(n + periods), risk_aversion, np.full(periods, risk_aversion / (tail * periods))]
    equality = np.pad(constraints.budget, ((0, 0), (0, 2 * periods + 1)))
    result = linprog(
        objective,
        A_ub=np.vstack((trading, peak_cumulative, peak_monotone, tail_excess)),
        b_ub=np.r_[constraints.upper, np.zeros(3 * periods)], A_eq=equality, b_eq=[1],
        bounds=[(0, constraints.limits.max_weight)] * n + [(0, None)] * (n + 2 * periods + 1),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"CDaR portfolio solve failed: {result.message}")
    return constraints.validate(result.x[:n])


def nested_target(alpha, history):
    """Cluster, optimize within each cluster, then optimize across the cluster sleeves."""
    n = len(alpha)
    covariance = shrink_covariance(history)
    vol = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(vol, vol)
    distance = np.sqrt(np.clip((1 - correlation) / 2, 0, 1))
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance, checks=False), method="average")
    groups = cut_tree(tree, n_clusters=min(3, n)).ravel()
    sleeves = np.zeros((n, groups.max() + 1))
    for group in range(sleeves.shape[1]):
        members = np.flatnonzero(groups == group)
        equal = np.full(len(members), 1 / len(members))
        local = WeightConstraints(equal, TradeLimits(2, 1))
        sleeves[members, group] = local.quadratic(12 * covariance[np.ix_(members, members)], -alpha[members])
    equal = np.full(sleeves.shape[1], 1 / sleeves.shape[1])
    outer = WeightConstraints(equal, TradeLimits(2, 1))
    combined = outer.quadratic(12 * sleeves.T @ covariance @ sleeves, -(sleeves.T @ alpha))
    return sleeves @ combined


def riskfolio_target(method, alpha, history, max_weight):
    import pandas as pd
    import riskfolio as rf

    symbols = [f"asset_{index}" for index in range(len(alpha))]
    frame = pd.DataFrame(history, columns=symbols)
    expected = pd.DataFrame([alpha], columns=symbols)
    sample_covariance = pd.DataFrame(shrink_covariance(history), index=symbols, columns=symbols)
    if method == "NCO":
        optimizer = rf.HCPortfolio(returns=frame, w_max=max_weight)
        result = optimizer.optimization(
            model="NCO", obj="Utility", rm="MV", l=6,
            method_mu="custom_mu", method_cov="custom_cov", custom_mu=expected,
            custom_cov=sample_covariance, linkage="average", k=min(3, len(alpha)),
        )
    else:
        optimizer = rf.Portfolio(returns=frame, upperlng=max_weight, alpha=0.10)
        optimizer.assets_stats()
        optimizer.mu = expected
        optimizer.cov = sample_covariance
        result = optimizer.optimization(
            model="Classic", obj="Utility", rm="MV" if method == "Mean-Variance" else "CDaR",
            l=6 if method == "Mean-Variance" else 0.10,
        )
    if result is None:
        raise RuntimeError(f"Riskfolio-Lib failed to solve {method}.")
    weights = result.reindex(symbols).iloc[:, 0].to_numpy()
    if not np.isfinite(weights).all():
        raise RuntimeError(f"Riskfolio-Lib returned missing weights for {method}.")
    return weights


METHODS = ("Top-K", "Mean-Variance", "CDaR", "NCO")


def target_weights(method, scores, history, previous, limits, top_k, alpha_scale, backend):
    n = len(scores)
    if (
        not 1 <= top_k <= n or not 1 / n <= limits.max_weight <= 1
        or not 0 <= limits.turnover <= 2 or alpha_scale <= 0
        or backend not in ("scipy", "riskfolio")
    ):
        raise ValueError("Invalid portfolio configuration.")
    constraints = WeightConstraints(previous, limits)
    if method == "Top-K":
        target = np.zeros(n)
        target[np.argsort(-scores, kind="stable")[:top_k]] = 1 / top_k
        return constraints.project(target)
    alpha = alpha_scale * (scores - scores.mean()) / max(scores.std(), 1e-12)
    if method not in METHODS:
        raise ValueError(f"Unknown portfolio method: {method}")
    if backend == "riskfolio":
        return constraints.project(riskfolio_target(method, alpha, history, limits.max_weight))
    if method == "Mean-Variance":
        return constraints.quadratic(12 * shrink_covariance(history), -alpha)
    if method == "CDaR":
        return conditional_drawdown(alpha, history, constraints)
    return constraints.project(nested_target(alpha, history))


def backtest(scores, days, returns, config, backend, method, execution_returns=None):
    if len(days) != len(scores) or not len(days) or np.any(np.diff(days) != 1):
        raise ValueError("Backtest requires one score vector per consecutive decision date.")
    risk_window = config["risk_window"]
    fills = returns if execution_returns is None else execution_returns
    limits = TradeLimits(config["turnover_cap"], config["weight_cap"])
    previous = np.full(returns.shape[1], 1 / returns.shape[1])
    weights = np.empty_like(scores, dtype=float)
    gross, turnover = np.empty((2, len(days)))
    for row, day in enumerate(days):
        history = returns[day + 1 - risk_window:day + 1]
        previous = previous if row == 0 else weights[row - 1] * (1 + fills[day]) / (1 + gross[row - 1])
        weights[row] = target_weights(
            method, scores[row], history, previous, limits, config["top_k"],
            config["alpha_scale"], backend,
        )
        turnover[row] = np.abs(weights[row] - previous).sum()
        gross[row] = weights[row] @ fills[day + 1]
    return weights, gross, turnover


def net_returns(gross, turnover, cost_bps):
    if not 0 <= cost_bps < 5000:
        raise ValueError("Invalid per-dollar trade cost in basis points.")
    return (1 - turnover * cost_bps / 10000) * (1 + gross) - 1
