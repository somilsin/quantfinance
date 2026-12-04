"""Walk-forward ranking and portfolio accounting on a synthetic equity panel."""

import argparse
import json
from pathlib import Path

import numpy as np


LOOKBACK = 5
LABEL_HORIZON = 2
REFIT_EVERY = 21
TOP_K = 3
COSTS_BPS = (0, 5, 10, 25)
SESSIONS_PER_YEAR = 252


def simulate_returns(seed: int, persistence: float, sessions: int = 1512) -> np.ndarray:
    """Generate a common market shock plus an asset-specific AR(1) process."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.008, (sessions, 1))
    innovations = rng.normal(0, 0.012, (sessions, 12))
    idiosyncratic = np.empty_like(innovations)
    idiosyncratic[0] = innovations[0]
    scale = np.sqrt(1 - persistence**2)
    for session in range(1, sessions):
        idiosyncratic[session] = (
            persistence * idiosyncratic[session - 1] + scale * innovations[session]
        )
    return 0.0002 + market + idiosyncratic


def make_features(returns: np.ndarray) -> np.ndarray:
    """Take a trailing five-session relative return mean available at each close."""
    relative = returns - returns.mean(axis=1, keepdims=True)
    running = np.vstack((np.zeros(returns.shape[1]), np.cumsum(relative, axis=0)))
    features = np.full_like(relative, np.nan)
    features[LOOKBACK - 1 :] = (running[LOOKBACK:] - running[:-LOOKBACK]) / LOOKBACK
    return features


def walk_forward(
    returns: np.ndarray, first_return: int, stop_return: int
) -> tuple[np.ndarray, list[dict]]:
    """Train only on returns already observed by each refit close."""
    first_decision = first_return - LABEL_HORIZON
    stop_decision = stop_return - LABEL_HORIZON
    if not LOOKBACK + LABEL_HORIZON <= first_decision < stop_decision:
        raise ValueError("Evaluation must start after enough history for the first fit.")
    if stop_return > len(returns):
        raise ValueError("Evaluation end exceeds the return history.")

    features = make_features(returns)
    relative_returns = returns - returns.mean(axis=1, keepdims=True)
    predictions = np.empty((stop_decision - first_decision, returns.shape[1]))
    fits = []
    for refit in range(first_decision, stop_decision, REFIT_EVERY):
        latest_train_decision = refit - LABEL_HORIZON
        train_decisions = np.arange(LOOKBACK - 1, latest_train_decision + 1)
        x = features[train_decisions].ravel()
        y = relative_returns[train_decisions + LABEL_HORIZON].ravel()
        # Both series are cross-sectionally centered, so use a slope without an intercept.
        norm = np.dot(x, x)
        slope = np.dot(x, y) / norm if norm > 0 else 0.0
        end = min(refit + REFIT_EVERY, stop_decision)
        predictions[refit - first_decision : end - first_decision] = slope * features[refit:end]
        fits.append({
            "refit_close": refit,
            "latest_training_decision_close": latest_train_decision,
            "latest_training_label_close": latest_train_decision + LABEL_HORIZON,
            "first_fill_close": refit + 1,
            "first_realized_close": refit + LABEL_HORIZON,
            "observations": int(x.size),
            "slope": float(slope),
        })
    return predictions, fits


def rank_weights(predictions: np.ndarray) -> np.ndarray:
    """Allocate equal weights across the three highest scores with stable tie order."""
    leaders = np.argsort(-predictions, axis=1, kind="stable")[:, :TOP_K]
    weights = np.zeros_like(predictions)
    np.put_along_axis(weights, leaders, 1 / TOP_K, axis=1)
    return weights


def portfolio_path(
    returns: np.ndarray, targets: np.ndarray, fee_bps: int
) -> tuple[np.ndarray, np.ndarray]:
    """Charge fees on traded notional and carry the drifted weights across fills."""
    holdings = np.zeros(targets.shape[1])
    net = np.empty(len(returns))
    turnover = np.empty(len(returns))
    fee_rate = fee_bps / 10_000
    for session, (asset_returns, target) in enumerate(zip(returns, targets, strict=True)):
        turnover[session] = np.abs(target - holdings).sum()
        gross = np.dot(target, asset_returns)
        net[session] = (1 - fee_rate * turnover[session]) * (1 + gross) - 1
        holdings = target * (1 + asset_returns) / (1 + gross)
    return net, turnover


def summarize(net: np.ndarray, turnover: np.ndarray) -> dict:
    wealth = np.append(1, np.cumprod(1 + net))
    peaks = np.maximum.accumulate(wealth)
    volatility = net.std(ddof=1)
    return {
        "sessions": len(net),
        "total_return": float(wealth[-1] - 1),
        "annualized_return": float(wealth[-1] ** (SESSIONS_PER_YEAR / len(net)) - 1),
        "annualized_volatility": float(volatility * np.sqrt(SESSIONS_PER_YEAR)),
        "annualized_sharpe_zero_cash_rate": (
            float(net.mean() / volatility * np.sqrt(SESSIONS_PER_YEAR)) if volatility > 0 else None
        ),
        "max_drawdown": float(np.min(wealth / peaks - 1)),
        "mean_daily_traded_fraction": float(turnover.mean()),
    }


def evaluate(returns: np.ndarray, start: int, stop: int) -> dict:
    predictions, fits = walk_forward(returns, start, stop)
    realized = returns[start:stop]
    targets = {
        "signal_top_three": rank_weights(predictions),
        "equal_weight": np.full_like(realized, 1 / realized.shape[1]),
    }
    results = {}
    for name, weights in targets.items():
        results[name] = {
            str(fee): summarize(*portfolio_path(realized, weights, fee))
            for fee in COSTS_BPS
        }
    return {"realized_session_range": [start, stop - 1], "fits": fits, "metrics_by_fee_bps": results}


def run(seed: int) -> dict:
    report = {"seed": seed, "numpy_version": np.__version__, "scenarios": {}}
    for name, persistence in (("injected_persistence", 0.4), ("zero_persistence_control", 0.0)):
        returns = simulate_returns(seed, persistence)
        validation_start, test_start = 907, 1209
        report["scenarios"][name] = {
            "asset_persistence": persistence,
            "development_realized_session_range": [0, validation_start - 1],
            "validation": evaluate(returns, validation_start, test_start),
            "test": evaluate(returns, test_start, len(returns)),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Nonnegative synthetic data seed")
    parser.add_argument("--output", type=Path, help="Optional destination for the JSON report")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    report = json.dumps(run(args.seed), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
