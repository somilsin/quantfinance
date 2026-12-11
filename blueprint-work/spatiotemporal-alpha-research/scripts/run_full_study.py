#!/usr/bin/env python
"""Run a synthetic, locally supplied Qlib or Coinbase candle study."""
import argparse
import importlib.util
import json
from importlib.metadata import version
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from research.explainability import regime_decay, tree_attributions, volatility_regimes
from research.features import (
    coinbase_panel, forward_returns, qlib_panel, rolling_graph, synthetic_panel, temporal_sequences, trade_returns,
)
from research.models.baselines import Ridge, lightgbm_regressor
from research.models.tcn_gat import train_predict
from research.portfolio_opt import METHODS, backtest, net_returns
from research.validation import (
    daily_metrics, deflated_sharpe, information_ratio, paired_block_test, period_sharpe, walk_forward,
)


def forecast(panel, config, folds, use_lightgbm, use_shap):
    y = forward_returns(trade_returns(panel), config["horizon"])
    graph = rolling_graph(panel.returns, config["correlation_window"], config["graph_neighbors"])
    self_graph = np.broadcast_to(np.eye(len(panel.assets), dtype=bool), graph.shape)
    model_names = ["Ridge"] + (["LightGBM"] if use_lightgbm else []) + ["TCN", "TCN-GAT"]
    forecasts = {name: [] for name in model_names}
    attributions = []
    features = panel.features
    for index, fold in enumerate(folds, start=1):
        train, test = fold.train, fold.test
        train_tabular = features[train].reshape(-1, features.shape[-1])
        test_tabular = features[test].reshape(-1, features.shape[-1])
        train_outcome = y[train].ravel()
        train_sequence = temporal_sequences(features, config["sequence"], train)
        test_sequence = temporal_sequences(features, config["sequence"], test)
        prediction_shape = (len(test), len(panel.assets))
        seed = config["seed"] + index
        ridge = Ridge(config["ridge_penalty"]).fit(train_tabular, train_outcome)
        forecasts["Ridge"].append(ridge.predict(test_tabular).reshape(prediction_shape))
        if use_lightgbm:
            tree = lightgbm_regressor(seed).fit(train_tabular, train_outcome)
            forecasts["LightGBM"].append(tree.predict(test_tabular).reshape(prediction_shape))
            if use_shap:
                frame = tree_attributions(tree, test_tabular, panel.feature_names)
                attributions.append(frame.assign(fold=index, observations=len(test_tabular)))
        for name, adjacency in (("TCN", self_graph), ("TCN-GAT", graph)):
            forecasts[name].append(train_predict(
                train_sequence, y[train], test_sequence, adjacency[train], adjacency[test],
                config["epochs"], seed,
            ))
    return {name: np.concatenate(values) for name, values in forecasts.items()}, attributions


def score_diagnostics(predictions, outcomes, dates, config, destination):
    rows, series = [], []
    for model, scores in predictions.items():
        ic, rank_ic, spread = daily_metrics(scores, outcomes)
        rows.append({
            "model": model, "mean_ic": np.nanmean(ic), "mean_rank_ic": np.nanmean(rank_ic),
            "icir": information_ratio(ic), "rank_icir": information_ratio(rank_ic),
            "mean_q5_minus_q1": np.nanmean(spread), "observations": np.isfinite(rank_ic).sum(),
        })
        series.append(pd.DataFrame({
            "decision_date": dates, "model": model, "ic": ic, "rank_ic": rank_ic, "q5_minus_q1": spread,
        }))
    paired = []
    rank_series = {frame["model"].iloc[0]: frame["rank_ic"].to_numpy() for frame in series}
    for baseline in ("Ridge", "LightGBM", "TCN"):
        if baseline in rank_series:
            effect, low, high, p_value = paired_block_test(
                rank_series["TCN-GAT"], rank_series[baseline], config["block_size"],
                config["bootstrap_repetitions"], config["seed"],
            )
            paired.append({
                "candidate": "TCN-GAT", "baseline": baseline, "mean_delta_rank_ic": effect,
                "pointwise_ci_low": low, "pointwise_ci_high": high, "one_sided_p": p_value,
                "bonferroni_p_planned_3": min(1, 3 * p_value) if np.isfinite(p_value) else np.nan,
            })
    daily = pd.concat(series, ignore_index=True)
    daily.to_csv(destination / "daily_alpha.csv", index=False)
    pd.DataFrame(rows).to_csv(destination / "alpha_ablation.csv", index=False)
    pd.DataFrame(paired).to_csv(destination / "paired_rank_ic.csv", index=False)
    return daily


def portfolio_diagnostics(predictions, days, panel, config, backend, destination):
    rows, series, holdings = [], [], []
    dates = panel.dates[days]
    costs = [0] + config["cost_bps"]
    cases = {}
    for model, scores in predictions.items():
        for method in METHODS:
            weights, gross, turnover = backtest(
                scores, days, panel.returns, config, backend, method, panel.execution_returns,
            )
            cases[model, method] = gross, turnover
            frame = pd.DataFrame(weights, index=dates, columns=panel.assets)
            holdings.append(frame.rename_axis("decision_date").assign(model=model, portfolio=method))
    pd.concat(holdings).to_csv(destination / "weights.csv")
    for bps in costs:
        net = {case: net_returns(gross, turnover, bps) for case, (gross, turnover) in cases.items()}
        estimates = np.array([period_sharpe(returns) for returns in net.values()])
        trial_variance = np.var(estimates, ddof=1)
        for (model, method), returns in net.items():
            gross, turnover = cases[model, method]
            confidence, p_value = deflated_sharpe(returns, len(cases), trial_variance)
            rows.append({
                "model": model, "portfolio": method, "cost_bps": bps,
                "sharpe_annualized": np.sqrt(config.get("periods_per_year", 252)) * period_sharpe(returns),
                "dsr": confidence,
                "dsr_tail_probability": p_value, "nominal_trials": len(cases),
                "trial_sharpe_variance_daily": trial_variance,
                "mean_l1_turnover": turnover.mean(), "max_l1_turnover": turnover.max(),
            })
            series.append(pd.DataFrame({
                "decision_date": dates, "model": model, "portfolio": method, "cost_bps": bps,
                "gross_return": gross, "net_return": returns, "l1_turnover": turnover,
            }))
    branches = pd.concat(series, ignore_index=True)
    branches.to_csv(destination / "daily_portfolio.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(destination / "portfolio_ablation.csv", index=False)
    return branches, summary


def save_figures(daily, branches, destination):
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for model, series in daily.groupby("model"):
        mean_rank = series["rank_ic"].rolling(20, min_periods=20).mean()
        axes[0].plot(series["decision_date"], mean_rank, label=model)
    axes[0].axhline(0, color="0.65", lw=0.8)
    axes[0].set_ylabel("20-session mean RankIC")
    for model, series in branches.query("portfolio == 'Top-K' and cost_bps == 10").groupby("model"):
        wealth = (1 + series["net_return"]).cumprod()
        axes[1].plot(series["decision_date"], wealth, label=model)
    axes[1].set_ylabel("Top-K wealth, 10 bps")
    axes[1].set_xlabel("Decision date")
    for axis in axes:
        axis.legend(loc="best", frameon=False)
        axis.grid(alpha=0.13)
    fig.tight_layout()
    fig.savefig(destination / "out_of_sample.png", dpi=150)
    plt.close(fig)


def write_tex_results(summary, destination):
    table = summary[summary["portfolio"] == "Top-K"]
    lines = []
    for model, rows in table.groupby("model", sort=False):
        sharpe = rows.set_index("cost_bps")["sharpe_annualized"]
        p_value = rows.set_index("cost_bps")["dsr_tail_probability"].get(10, np.nan)
        values = [sharpe.get(cost, np.nan) for cost in (0, 5, 10, 20)] + [p_value]
        cells = [f"{value:.3f}" if np.isfinite(value) else "--" for value in values]
        lines.append(" & ".join([model] + cells) + r" \\")
    (destination / "top_k_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "results")
    parser.add_argument("--portable", action="store_true", help="Use SciPy and skip unavailable LightGBM or SHAP.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--qlib-provider")
    source.add_argument("--coinbase-candles", type=Path)
    parser.add_argument("--instruments", nargs="+")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--region", default="us")
    args = parser.parse_args()
    if args.qlib_provider and (not args.instruments or not args.start or not args.end):
        parser.error("The local Qlib path requires --instruments, --start and --end.")
    if not args.qlib_provider and any((args.instruments, args.start, args.end)):
        parser.error("A provider is required to specify Qlib instruments or dates.")
    requested = {"lightgbm", "shap"}
    if not args.portable:
        requested.add("riskfolio")
    if args.qlib_provider:
        requested.add("qlib")
    missing = sorted(module for module in requested if importlib.util.find_spec(module) is None)
    if any(module in {"riskfolio", "qlib"} or not args.portable for module in missing):
        parser.error(f"Missing dependencies: {', '.join(missing)}. Install the full extra or use --portable for synthetic data.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if not set(config["cost_bps"]) == {5, 10, 20} or len(config["cost_bps"]) != 3:
        parser.error("cost_bps must contain 5, 10 and 20 exactly once.")
    if min(config["sequence"], config["risk_window"], config["epochs"]) < 1 or config["risk_window"] < 3:
        parser.error("Need a positive sequence and epoch count and at least three risk observations.")
    if args.qlib_provider:
        panel = qlib_panel(args.qlib_provider, args.instruments, args.start, args.end, args.region)
    elif args.coinbase_candles:
        panel = coinbase_panel(args.coinbase_candles)
        config["periods_per_year"] = 365
    else:
        panel = synthetic_panel(config["days"], config["assets"], config["seed"])
    first = max(20 + config["sequence"] - 1, config["correlation_window"], config["risk_window"] - 1)
    if args.qlib_provider:
        first = max(first, 60 + config["sequence"])
    label_horizon = config["horizon"] + panel.execution_delay
    folds = list(walk_forward(
        first, len(panel.dates) - label_horizon, config["min_train"], config["folds"],
        label_horizon, config["embargo"],
    ))
    predictions, shap_rows = forecast(panel, config, folds, "lightgbm" not in missing, "shap" not in missing)
    days = np.concatenate([fold.test for fold in folds])
    dates = panel.dates[days]
    outcomes = forward_returns(trade_returns(panel), config["horizon"])[days]
    backend = "scipy" if args.portable else "riskfolio"
    args.out.mkdir(parents=True, exist_ok=True)
    score_table = score_diagnostics(predictions, outcomes, dates, config, args.out)
    regimes = volatility_regimes(panel.returns, folds, config["risk_window"])
    regime_decay(predictions, days, trade_returns(panel), regimes, config["decay_horizons"]).to_csv(
        args.out / "regime_decay.csv", index=False,
    )
    if shap_rows:
        pd.concat(shap_rows, ignore_index=True).to_csv(args.out / "lightgbm_shap.csv", index=False)
    branches, summary = portfolio_diagnostics(predictions, days, panel, config, backend, args.out)
    save_figures(score_table, branches, args.out)
    write_tex_results(summary, args.out)
    def timestamps(indices):
        return panel.dates[indices].strftime("%Y-%m-%d").tolist()

    packages = ["numpy", "scipy", "pandas", "torch", "matplotlib", "PyYAML"]
    packages.extend(
        distribution for distribution, used in (
            ("lightgbm", "LightGBM" in predictions),
            ("shap", bool(shap_rows)),
            ("riskfolio-lib", backend == "riskfolio"),
            ("pyqlib", bool(args.qlib_provider)),
        ) if used
    )
    provenance = {
        "dataset": panel.source, "assets": list(panel.assets), "backend": backend,
        "models": list(predictions), "missing_requested_dependencies": missing,
        "qlib_used": bool(args.qlib_provider), "shap_used": bool(shap_rows),
        "decision_days": len(days), "data_dates": timestamps([0, -1]),
        "execution_delay_buckets": panel.execution_delay,
        "folds": [{
            "train_start_end": timestamps([fold.train[0], fold.train[-1]]),
            "last_train_label_end": panel.dates[fold.train[-1] + label_horizon].strftime("%Y-%m-%d"),
            "test_start_end": timestamps([fold.test[0], fold.test[-1]]),
        } for fold in folds],
        "runtime": {"python": sys.version.split()[0], **{
            package: version(package) for package in packages
        }},
        "config": config,
    }
    (args.out / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(predictions)} models x {len(METHODS)} portfolios over {len(days)} decisions ({panel.source}, {backend}).")


if __name__ == "__main__":
    main()
