"""Causal schedule policies and the discrete Almgren–Chriss solution."""

import numpy as np


def almgren_chriss_inventory(quantity, periods, impact, risk):
    """Minimize impact * sum(diff(x)^2) + risk * sum(x[1:-1]^2)."""
    if quantity < 0 or periods < 1 or impact <= 0 or risk < 0:
        raise ValueError("invalid Almgren-Chriss parameters")
    remaining = np.arange(periods, -1, -1)
    if risk == 0:
        return quantity * remaining / periods
    kappa = 2 * np.arcsinh(0.5 * np.sqrt(risk / impact))
    # Stable evaluation of sinh(kappa * remaining) / sinh(kappa * periods).
    numerator = np.exp(-kappa * (periods - remaining)) * -np.expm1(-2 * kappa * remaining)
    return quantity * numerator / -np.expm1(-2 * kappa * periods)


def twap(simulator, observation):
    return {"fraction": 1 / (simulator.horizon - simulator.step_index), "passive": 0}


def vwap(simulator, observation):
    profile = simulator.volume_profile[simulator.step_index :]
    return {"fraction": float(profile[0] / profile.sum()), "passive": 0}


def mpc(simulator, observation, risk_aversion=0.006, volatility_prior=6.0):
    periods = simulator.horizon - simulator.step_index
    if not simulator.remaining:
        return {"fraction": 0.0, "passive": 0}
    observed_returns = min(simulator.step_index, 8)
    weight = max(0, observed_returns - 1) / (max(0, observed_returns - 1) + 3)
    vol_variance = weight * float(observation[4]) ** 2 + (1 - weight) * volatility_prior**2
    avg_volume = float(simulator.volume_profile[simulator.step_index :].mean())
    # Convert model price impact of trading a full parent to bps per unit parent.
    impact = simulator.impact.temporary_bps * simulator.quantity / avg_volume
    if impact <= 0:
        raise ValueError("analytical MPC requires positive temporary impact")
    if simulator.impact.volume_exponent != 1:
        raise ValueError("analytical MPC assumes linear temporary impact")
    schedule = almgren_chriss_inventory(1.0, periods, impact, risk_aversion * vol_variance)
    return {"fraction": float(1 - schedule[1]), "passive": 0}
