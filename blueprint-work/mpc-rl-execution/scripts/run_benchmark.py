"""Compare four policies on the exact held-out scenarios recorded in a PPO checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from exec_sim.baselines import mpc, twap, vwap
from exec_sim.evaluation import compare
from exec_sim.ppo_cvar_agent import ActorCritic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--json", type=Path, help="save the metrics with unrounded values")
    args = parser.parse_args()
    torch.set_num_threads(1)
    reports = []
    for path in args.checkpoint:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        settings = checkpoint["metadata"]
        if settings.get("schema") != 1:
            parser.error(f"unexpected checkpoint schema in {path}")
        model = ActorCritic(settings["horizon"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        days = range(*settings["day_intervals"]["test"])
        rows = compare(
            {"TWAP": twap, "VWAP": vwap, "AC-MPC": mpc, "PPO-CVaR": model.policy},
            days, settings["seed"], horizon=settings["horizon"], quantity=settings["quantity"],
        )
        reports.append({"checkpoint": settings, "episodes_per_regime": len(days), "rows": rows})
        print(f"Fold {settings['fold']} · {len(days)} held-out episodes per regime")
        print(f"{'Regime':<8} {'Policy':<10} {'Mean IS':>9} {'IS SD':>9} {'CVaR95':>9} {'Savings SR':>10} {'Fill %':>8} {'Pre-sweep %':>12}")
        for row in rows:
            ratio = row["savings_sharpe"]
            ratio_text = "n/a" if ratio is None else f"{ratio:.3f}"
            print(
                f"{row['regime']:<8} {row['policy']:<10} {row['mean_is_bps']:9.3f} "
                f"{row['is_std_bps']:9.3f} {row['cvar95_bps']:9.3f} {ratio_text:>10} "
                f"{100 * row['fill_rate']:8.2f} {100 * row['pre_sweep_fill_rate']:12.2f}"
            )
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
