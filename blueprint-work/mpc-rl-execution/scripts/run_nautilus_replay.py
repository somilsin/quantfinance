"""Replay one synthetic scenario in the NautilusTrader backtest engine."""

import argparse
import json
from pathlib import Path

from exec_sim.baselines import mpc, twap, vwap
from exec_sim.market_impact import REGIMES
from exec_sim.nautilus_strategy import run_synthetic_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=["twap", "vwap", "mpc", "ppo"], default="twap")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--regime", choices=REGIMES, default="normal")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    parameters = {"seed": args.seed, "sigma": REGIMES[args.regime]}
    if args.policy == "ppo":
        if args.checkpoint is None:
            parser.error("--policy ppo requires --checkpoint")
        import torch

        from exec_sim.ppo_cvar_agent import ActorCritic

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        settings = checkpoint["metadata"]
        parameters.update(horizon=settings["horizon"], quantity=settings["quantity"])
        model = ActorCritic(settings["horizon"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        policy = model.policy
    else:
        policy = {"twap": twap, "vwap": vwap, "mpc": mpc}[args.policy]
    print(json.dumps(run_synthetic_replay(policy, **parameters), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
