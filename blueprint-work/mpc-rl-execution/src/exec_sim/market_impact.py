"""Reproducible exogenous L2 ladders with separate endogenous execution impact."""

from dataclasses import dataclass

import numpy as np


BPS = 10_000.0
REGIMES = {"low": 2.0, "normal": 6.0, "high": 12.0}


@dataclass(frozen=True)
class ImpactModel:
    temporary_bps: float = 16.0
    permanent_bps: float = 3.0
    volume_exponent: float = 1.0
    sweep_penalty_bps: float = 18.0
    taker_bps: float = 1.0
    maker_bps: float = -0.2

    def __post_init__(self):
        if min(self.temporary_bps, self.permanent_bps, self.sweep_penalty_bps) < 0:
            raise ValueError("impact and sweep penalty must be nonnegative")
        if self.volume_exponent <= 0:
            raise ValueError("volume exponent must be positive")

    def temporary(self, quantity, volume):
        return self.temporary_bps * (quantity / volume) ** self.volume_exponent

    def permanent(self, quantity, reference_volume):
        return self.permanent_bps * quantity / reference_volume


@dataclass(frozen=True)
class MarketPath:
    mid: np.ndarray
    half_spread_bps: np.ndarray
    bid_depth: np.ndarray
    ask_depth: np.ndarray
    volume: np.ndarray
    passive_draw: np.ndarray


def expected_volume(horizon):
    """Ex-ante U-shaped profile, also used to generate exogenous volume."""
    times = (np.arange(horizon) + 0.5) / horizon
    return 850.0 + 1000.0 * (2 * times - 1) ** 2


def generate_market(seed, horizon, sigma_bps, arrival=100.0):
    rng = np.random.default_rng(seed)
    vol_shocks, return_shocks = rng.normal(size=(2, horizon))
    log_vol = np.zeros(horizon)
    for step in range(1, horizon):
        log_vol[step] = 0.88 * log_vol[step - 1] + 0.21 * vol_shocks[step]
    moves = sigma_bps * np.exp(log_vol) * return_shocks / BPS
    mid = arrival * np.exp(np.r_[0.0, np.cumsum(moves)])
    half_spread = (0.85 + 0.12 * sigma_bps) * np.exp(rng.normal(0, 0.22, horizon))
    volume = expected_volume(horizon) * np.exp(rng.normal(0, 0.34, horizon))
    imbalance = np.tanh(rng.normal(0, 0.45, horizon))
    levels = np.array([0.13, 0.18, 0.22, 0.27, 0.32])
    bid_depth = np.maximum(1, np.rint(volume[:, None] * (1 + imbalance[:, None]) * levels)).astype(int)
    ask_depth = np.maximum(1, np.rint(volume[:, None] * (1 - imbalance[:, None]) * levels)).astype(int)
    return MarketPath(mid, half_spread, bid_depth, ask_depth, volume, rng.random(horizon))


def sweep_offset_bps(quantity, depth, half_spread, level_spacing=0.8):
    """Average adverse offset against displayed depth and modeled residual liquidity."""
    if quantity <= 0:
        raise ValueError("a sweep must have positive quantity")
    offsets = half_spread + level_spacing * np.arange(len(depth))
    preceding = np.r_[0, np.cumsum(depth[:-1])]
    fills = np.clip(quantity - preceding, 0, depth)
    remaining = quantity - fills.sum()
    residual_offset = offsets[-1] + level_spacing * (1 + remaining / depth[-1])
    return float((fills @ offsets + remaining * residual_offset) / quantity)
