"""Train PPO on expanding synthetic windows and select checkpoints on validation."""

import argparse
import json
from pathlib import Path

import torch

from exec_sim.evaluation import walk_forward
from exec_sim.ppo_cvar_agent import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--quantity", type=int, default=1000)
    parser.add_argument("--train-days", type=int, default=180)
    parser.add_argument("--validation-days", type=int, default=40)
    parser.add_argument("--test-days", type=int, default=100)
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--updates", type=int, default=80)
    parser.add_argument("--batch-episodes", type=int, default=60)
    parser.add_argument("--alpha", type=float, default=0.95)
    parser.add_argument("--risk-weight", type=float, default=0.3)
    args = parser.parse_args()
    if args.seed < 0 or min(args.train_days, args.validation_days, args.folds) < 1 or args.test_days < 2:
        parser.error("positive train/validation/folds, at least two test days and a nonnegative seed required")
    args.output.mkdir(parents=True, exist_ok=True)
    folds = walk_forward(args.train_days, args.validation_days, args.test_days, args.folds)
    for index, fold in enumerate(folds, 1):
        state, best_update, history = train(
            fold, seed=args.seed, horizon=args.horizon, quantity=args.quantity, updates=args.updates,
            batch_episodes=args.batch_episodes, alpha=args.alpha, risk_weight=args.risk_weight,
        )
        report = {
            "schema": 1,
            "fold": index,
            "seed": args.seed,
            "horizon": args.horizon,
            "quantity": args.quantity,
            "alpha": args.alpha,
            "risk_weight": args.risk_weight,
            "batch_episodes": args.batch_episodes,
            "best_update": best_update,
            "day_intervals": {key: [period.start, period.stop] for key, period in vars(fold).items()},
        }
        checkpoint = args.output / f"fold-{index:02d}.pt"
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"metadata": report, "state_dict": state}, temporary)
        temporary.replace(checkpoint)
        checkpoint.with_suffix(".json").write_text(json.dumps({**report, "history": history}, indent=2) + "\n")
        print(f"Fold {index}: selected update {best_update}; weights saved to {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
