"""Integer child fills, finite horizon and cash implementation-shortfall accounting."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .market_impact import BPS, ImpactModel, MarketPath, expected_volume, generate_market, sweep_offset_bps

try:
    import gymnasium as gym
except ModuleNotFoundError as error:
    if error.name != "gymnasium":
        raise
    gym = None


@dataclass(frozen=True)
class Fill:
    step: int
    quantity: int
    price: float
    fee: float
    slippage_bps: float
    implementation_shortfall_bps: float
    passive: bool
    forced: bool


class ExecutionSimulator:
    """Gymnasium-independent transition engine, shared with the optional wrapper."""

    def __init__(self, horizon=20, quantity=1000, sigma_bps=6.0, side=1, impact=None):
        if not isinstance(horizon, Integral) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        if not isinstance(quantity, Integral) or quantity < 1:
            raise ValueError("quantity must be a positive integer")
        if side not in {-1, 1} or not np.isfinite(sigma_bps) or sigma_bps < 0:
            raise ValueError("side must be +1 (buy) or -1 (sell) and volatility nonnegative")
        self.horizon = horizon
        self.quantity = quantity
        self.sigma_bps = sigma_bps
        self.side = side
        self.impact = impact or ImpactModel()
        self.volume_profile = expected_volume(horizon)
        self.step_index = horizon

    def reset(self, *, seed=None, options=None):
        options = options or {}
        path = options.get("market_path")
        profile = np.asarray(options.get("volume_profile", expected_volume(self.horizon)), dtype=float)
        if path is not None and (
            not isinstance(path, MarketPath)
            or path.mid.shape != (self.horizon + 1,)
            or any(array.shape != (self.horizon,) for array in (path.half_spread_bps, path.volume, path.passive_draw))
            or any(depth.ndim != 2 or depth.shape[0] != self.horizon or not depth.shape[1]
                   for depth in (path.bid_depth, path.ask_depth))
            or any(not np.isfinite(array).all() or np.any(array <= 0)
                   for array in (path.mid, path.volume, path.bid_depth, path.ask_depth))
            or not np.isfinite(path.half_spread_bps).all() or np.any(path.half_spread_bps < 0)
            or not np.all((0 <= path.passive_draw) & (path.passive_draw <= 1))
        ):
            raise ValueError("Provide a finite market path aligned with the episode horizon.")
        if profile.shape != (self.horizon,) or not np.isfinite(profile).all() or np.any(profile <= 0):
            raise ValueError("Provide a positive ex-ante volume value per step.")
        self.path = generate_market(seed, self.horizon, self.sigma_bps) if path is None else path
        self.volume_profile = profile
        self.step_index = 0
        self.remaining = self.quantity
        self.arrival = float(self.path.mid[0])
        self.permanent_bps = 0.0
        self.recent_impact_bps = 0.0
        self.fills = []
        self.swept = 0
        return self.observation(), self.info()

    def observation(self):
        index = min(self.step_index, self.horizon - 1)
        bids, asks = self.path.bid_depth[index].sum(), self.path.ask_depth[index].sum()
        start = max(0, self.step_index - 8)
        returns = BPS * np.diff(np.log(self.path.mid[start : self.step_index + 1]))
        rolling_vol = np.std(returns, ddof=1) if len(returns) >= 2 else 0.0
        return np.array(
            [
                self.remaining / self.quantity,
                (self.horizon - self.step_index) / self.horizon,
                2 * self.path.half_spread_bps[index],
                self.side * (bids - asks) / (bids + asks),
                rolling_vol,
                self.recent_impact_bps,
            ],
            dtype=np.float32,
        )

    def info(self):
        return {
            "remaining": self.remaining,
            "shortfall_bps": sum(fill.implementation_shortfall_bps for fill in self.fills),
            "fill_rate": (self.quantity - self.remaining) / self.quantity,
            "pre_sweep_fill_rate": (self.quantity - self.remaining - self.swept) / self.quantity,
            "forced_quantity": self.swept,
        }

    def step(self, action):
        if self.step_index >= self.horizon:
            raise RuntimeError("reset before stepping a finished episode")
        fraction = float(np.asarray(action["fraction"]).item())
        passive = action["passive"]
        if not 0 <= fraction <= 1 or passive not in (0, 1):
            raise ValueError("fraction must be in [0, 1] and passive must be 0 or 1")
        target = min(self.remaining, int(round(fraction * self.remaining)))
        first_new_fill = len(self.fills)
        self.recent_impact_bps = 0.0
        if target:
            quantity = self._passive_quantity(target) if passive else target
            if quantity:
                self._execute(quantity, bool(passive))
        self.step_index += 1
        terminated = self.step_index == self.horizon
        if terminated and self.remaining:
            self.swept = self.remaining
            self._execute(self.swept, passive=False, forced=True)
        new_fills = tuple(self.fills[first_new_fill:])
        reward = -sum(fill.implementation_shortfall_bps for fill in new_fills)
        return self.observation(), float(reward), terminated, False, dict(self.info(), fills=new_fills)

    def _passive_quantity(self, target):
        # Resting on our touch fills when outside flow trades through the queue.
        step = self.step_index
        move_bps = self.side * BPS * np.log(self.path.mid[step + 1] / self.path.mid[step])
        adverse_move = np.clip(-move_bps / max(self.sigma_bps, 1.0), -2.0, 2.0)
        flow = self.path.volume[step] * np.clip(
            0.45 + 0.48 * self.path.passive_draw[step] + 0.10 * adverse_move, 0.0, 1.0
        )
        queue = self.path.bid_depth if self.side == 1 else self.path.ask_depth
        queue_ahead = 2.6 * queue[step, 0]
        return min(target, max(0, int(flow - queue_ahead)))

    def _execute(self, quantity, passive, forced=False):
        step = self.step_index
        index = min(step, self.horizon - 1)
        previous = self.path.mid[step]
        half_spread = self.path.half_spread_bps[index]
        depth = self.path.ask_depth[index] if self.side == 1 else self.path.bid_depth[index]
        offset = -half_spread if passive else sweep_offset_bps(quantity, depth, half_spread)
        temporary = self.impact.temporary(quantity, self.path.volume[index])
        permanent = self.impact.permanent(quantity, self.volume_profile.sum())
        # Average pre- and post-child permanent displacement removes the diagonal bias.
        impact = offset + temporary + self.permanent_bps + 0.5 * permanent
        penalty = self.impact.sweep_penalty_bps if forced else 0.0
        price = float(previous + self.side * self.arrival * (impact + penalty) / BPS)
        fee_bps = self.impact.maker_bps if passive else self.impact.taker_bps
        fee = quantity * price * fee_bps / BPS
        shortfall = BPS * (self.side * quantity * (price - self.arrival) + fee) / (
            self.quantity * self.arrival
        )
        self.fills.append(Fill(step, quantity, price, fee, impact + penalty, shortfall, passive, forced))
        self.remaining -= quantity
        self.permanent_bps += permanent
        self.recent_impact_bps += temporary + permanent


if gym is not None:
    class ExecutionEnv(gym.Env):
        """Gymnasium wrapper, exposing physical units for the six state features."""

        metadata = {"render_modes": []}

        def __init__(self, **kwargs):
            super().__init__()
            self.simulator = ExecutionSimulator(**kwargs)
            self.observation_space = gym.spaces.Box(
                low=np.array([0, 0, 0, -1, 0, 0], dtype=np.float32),
                high=np.array([1, 1, np.inf, 1, np.inf, np.inf], dtype=np.float32),
                dtype=np.float32,
            )
            self.action_space = gym.spaces.Dict(
                fraction=gym.spaces.Box(0, 1, shape=(1,), dtype=np.float32),
                passive=gym.spaces.Discrete(2),
            )

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            path_seed = int(self.np_random.integers(0, 2**32)) if seed is None else seed
            return self.simulator.reset(seed=path_seed, options=options)

        def step(self, action):
            return self.simulator.step(action)
else:
    class ExecutionEnv:
        def __init__(self, **kwargs):
            raise ImportError("Install gymnasium to use ExecutionEnv")
