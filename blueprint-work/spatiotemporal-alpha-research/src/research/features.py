"""Build features for a point-in-time, balanced daily panel."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    assets: tuple[str, ...]
    returns: np.ndarray
    features: np.ndarray
    feature_names: tuple[str, ...]
    source: str
    execution_returns: np.ndarray | None = None
    execution_delay: int = 0


def coinbase_panel(path):
    """Read a complete daily Coinbase panel captured with market-validation/capture.py."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(data) < 5 or any(item["seconds"] != 86_400 for item in data.values()):
        raise ValueError("Provide at least five daily Coinbase products.")
    rows = np.asarray([item["candles"] for item in data.values()], dtype=float)
    timestamps = rows[0, :, 0]
    if not np.all(rows[:, :, 0] == timestamps) or not np.all(np.diff(timestamps) == 86_400):
        raise ValueError("Coinbase products need identical consecutive UTC buckets without interpolation.")
    low, high, opening, close, volume = rows[:, :, 1:].transpose(2, 1, 0)
    dates = pd.to_datetime(timestamps, unit="s", utc=True)
    panel = build_panel(dates, tuple(data), opening, high, low, close, volume, "Coinbase Exchange daily candles")
    # A decision uses a completed UTC bar. Leave one full bar before the modeled open fill.
    panel.execution_delay = 2
    open_returns = np.vstack((np.zeros(len(data)), opening[1:] / opening[:-1] - 1))
    panel.execution_returns = np.roll(open_returns, -panel.execution_delay, axis=0)
    panel.execution_returns[-panel.execution_delay:] = np.nan
    return panel


def trade_returns(panel):
    return panel.returns if panel.execution_returns is None else panel.execution_returns


def synthetic_panel(days, assets, seed):
    if days < 60 or assets < 5:
        raise ValueError("The study needs at least 60 dates and five assets.")
    rng = np.random.default_rng(seed)
    groups = np.arange(assets) % 3
    dates = pd.bdate_range("2018-01-01", periods=days)
    market_scale = np.where((np.arange(days) // 45) % 2, 0.009, 0.004)
    market = rng.normal(size=days) * market_scale
    sector = rng.normal(0, 0.004, (days, 3))
    noise = rng.normal(0, 0.006, (days, assets))
    returns = np.empty_like(noise)
    returns[0] = noise[0]
    for day in range(1, days):
        sign = 1 if (day // 90) % 2 == 0 else -1
        returns[day] = (
            market[day] + sector[day, groups] + noise[day]
            + sign * 0.22 * returns[day - 1]
        )
    close = 100 * np.cumprod(1 + returns, axis=0)
    open_price = np.vstack((np.full(assets, 100), close[:-1]))
    high = np.maximum(close, open_price) * (1 + rng.uniform(0.001, 0.008, close.shape))
    low = np.minimum(close, open_price) * (1 - rng.uniform(0.001, 0.008, close.shape))
    volume = 1e6 * np.exp(24 * np.abs(returns) + rng.normal(0, 0.3, close.shape))
    symbols = tuple(f"SYN{i:03}" for i in range(assets))
    return build_panel(dates, symbols, open_price, high, low, close, volume, "synthetic")


def qlib_panel(provider_uri, instruments, start, end, region):
    """Read a local Qlib provider and benchmark against its Alpha158 expressions."""
    import qlib
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D

    provider = Path(provider_uri).resolve(strict=True)
    qlib.init(provider_uri=str(provider), region=region)
    symbols = tuple(instruments)
    names = ["open", "high", "low", "close", "volume"]
    ohlcv = D.features(list(symbols), [f"${name}" for name in names], start, end, freq="day")
    dates = pd.DatetimeIndex(sorted(ohlcv.index.get_level_values("datetime").unique()))
    ordered_index = pd.MultiIndex.from_product((symbols, dates), names=("instrument", "datetime"))
    ohlcv = ohlcv.reindex(ordered_index)
    matrices = ohlcv.to_numpy().reshape(len(symbols), len(dates), 5).transpose(2, 1, 0)
    if not np.isfinite(matrices).all():
        raise ValueError("This adapter needs a complete daily panel for the supplied instruments.")
    panel = build_panel(dates, symbols, *matrices, "Qlib local daily panel")
    expressions, alpha_names = Alpha158DL.get_feature_config()
    alpha = D.features(list(symbols), expressions, start, end, freq="day").reindex(ordered_index)
    # Neutral-fill undefined same-date ratios; retain raw point-in-time features either way.
    values = alpha.to_numpy().reshape(len(symbols), len(dates), len(alpha_names)).transpose(1, 0, 2)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    panel.features = np.concatenate((panel.features, values), axis=-1)
    panel.feature_names += tuple(alpha_names)
    return panel


def build_panel(dates, symbols, open_price, high, low, close, volume, source):
    arrays = (open_price, high, low, close, volume)
    if any(not np.isfinite(a).all() or np.any(a <= 0) for a in arrays):
        raise ValueError("OHLCV inputs must be finite and positive.")
    dates = pd.DatetimeIndex(dates)
    if not dates.is_monotonic_increasing or dates.has_duplicates or len(set(symbols)) != len(symbols):
        raise ValueError("Dates must be strictly increasing and instruments must be unique.")
    log_close = pd.DataFrame(np.log(close))
    log_volume = pd.DataFrame(np.log(volume))
    log_returns = log_close.diff()
    records = {
        "open_to_close": np.log(close / open_price),
        "range": np.log(high / low),
        "close_location": (close - low) / np.maximum(high - low, 1e-12),
        "market_relative_return": log_returns.sub(log_returns.mean(axis=1), axis=0),
    }
    for window in (1, 3, 5, 10, 20):
        momentum = log_close.diff(window)
        records[f"return_{window}"] = momentum
        records[f"momentum_rank_{window}"] = momentum.rank(pct=True, axis=1)
    for window in (5, 20):
        records[f"volatility_{window}"] = log_returns.rolling(window).std()
        records[f"relative_volume_{window}"] = log_volume - log_volume.rolling(window).mean()
        records[f"price_vs_mean_{window}"] = log_close - log_close.rolling(window).mean()
    features = np.stack([np.asarray(values) for values in records.values()], axis=-1)
    returns = np.vstack((np.zeros(len(symbols)), close[1:] / close[:-1] - 1))
    return Panel(dates, tuple(symbols), returns, features, tuple(records), source)


def forward_returns(returns, horizon):
    if not 1 <= horizon < len(returns):
        raise ValueError("Invalid forward-return horizon.")
    wealth = np.concatenate((np.ones_like(returns[:1]), np.cumprod(1 + returns, axis=0)))
    result = np.full_like(returns, np.nan)
    result[:-horizon] = wealth[horizon + 1:] / wealth[1:-horizon] - 1
    return result


def rolling_graph(returns, window, neighbors):
    """Edges from absolute correlations of returns ending on the decision date."""
    n_assets = returns.shape[1]
    if not 3 <= window <= len(returns) or not 0 <= neighbors < n_assets:
        raise ValueError("Invalid graph window or number of neighbors.")
    identity = np.eye(n_assets, dtype=bool)
    adjacency = np.repeat(identity[None, :, :], len(returns), axis=0)
    for day in range(window, len(returns)):
        recent = returns[day + 1 - window:day + 1]
        centered = recent - recent.mean(axis=0)
        denominator = np.outer(np.linalg.norm(centered, axis=0), np.linalg.norm(centered, axis=0))
        correlation = np.divide(
            centered.T @ centered, denominator,
            out=np.zeros_like(denominator), where=denominator > 0,
        )
        strength = np.abs(correlation)
        np.fill_diagonal(strength, -np.inf)
        nearest = np.argsort(-strength, axis=1, kind="stable")[:, :neighbors]
        adjacency[day, np.arange(n_assets)[:, None], nearest] = True
        adjacency[day] |= adjacency[day].T
    return adjacency


def temporal_sequences(features, length, days):
    offsets = np.arange(1 - length, 1)
    windows = features[days[:, None] + offsets]
    return windows.transpose(0, 2, 1, 3)
