"""Paired Monte Carlo experiments and empirical upper-tail cost statistics."""

from dataclasses import dataclass

import numpy as np

from .env import ExecutionSimulator
from .market_impact import REGIMES


@dataclass(frozen=True)
class WalkForwardFold:
    train: range
    validation: range
    test: range


def walk_forward(train_days, validation_days, test_days, folds=1):
    if min(train_days, validation_days, test_days, folds) < 1:
        raise ValueError("every split and the number of folds must be positive")
    for fold in range(folds):
        train_end = train_days + fold * test_days
        validation_end = train_end + validation_days
        yield WalkForwardFold(
            range(train_end),
            range(train_end, validation_end),
            range(validation_end, validation_end + test_days),
        )


def episode_seed(seed, day, regime):
    return int(np.random.SeedSequence([seed, day, tuple(REGIMES).index(regime)]).generate_state(1)[0])


def rollout(policy, regime, seed, **simulation):
    simulator = ExecutionSimulator(sigma_bps=REGIMES[regime], **simulation)
    observation, _ = simulator.reset(seed=seed)
    for _ in range(simulator.horizon):
        observation, _, _, _, summary = simulator.step(policy(simulator, observation))
    return summary


def tail_loss(costs, alpha=0.95):
    """Return the empirical VaR threshold and Rockafellar–Uryasev CVaR."""
    ordered = np.sort(np.asarray(costs, dtype=float))
    if ordered.ndim != 1 or not ordered.size or not 0 < alpha < 1:
        raise ValueError("CVaR needs a nonempty vector and alpha in (0, 1)")
    var = float(ordered[int(np.ceil(alpha * ordered.size)) - 1])
    cvar = var + np.maximum(ordered - var, 0).mean() / (1 - alpha)
    return var, float(cvar)


def metrics(episodes, twap_episodes):
    costs = np.array([episode["shortfall_bps"] for episode in episodes])
    twap_costs = np.array([episode["shortfall_bps"] for episode in twap_episodes])
    if costs.shape != twap_costs.shape or len(costs) < 2:
        raise ValueError("paired metrics require at least two common episodes")
    savings = twap_costs - costs
    savings_std = np.std(savings, ddof=1)
    return {
        "mean_is_bps": float(costs.mean()),
        "is_std_bps": float(costs.std(ddof=1)),
        "cvar95_bps": tail_loss(costs)[1],
        "savings_sharpe": float(savings.mean() / savings_std) if savings_std else None,
        "fill_rate": float(np.mean([episode["fill_rate"] for episode in episodes])),
        "pre_sweep_fill_rate": float(np.mean([episode["pre_sweep_fill_rate"] for episode in episodes])),
    }


def compare(policies, days, seed, **simulation):
    rows = []
    for regime in REGIMES:
        runs = {
            name: [rollout(policy, regime, episode_seed(seed, day, regime), **simulation) for day in days]
            for name, policy in policies.items()
        }
        for name, episodes in runs.items():
            rows.append({"regime": regime, "policy": name, **metrics(episodes, runs["TWAP"])})
    return rows
