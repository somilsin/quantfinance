"""Deep BSDE for correlated GBM arithmetic basket options."""

import argparse
import json
from time import perf_counter

import torch
from torch import nn

from numerics import analytical_call, basket_mc, crank_nicolson_call, heston_mc


class BasketSolver(nn.Module):
    def __init__(self, assets, steps, rate=0.04, volatility=0.20, correlation=0.25, width=24):
        super().__init__()
        self.assets, self.steps = assets, steps
        self.rate, self.volatility = rate, volatility
        covariance = torch.full((assets, assets), correlation)
        covariance.fill_diagonal_(1.)
        self.register_buffer('correlation', torch.linalg.cholesky(covariance))
        self.initial_value = nn.Parameter(torch.tensor(0.06))
        self.initial_gradient = nn.Parameter(torch.full((assets,), 0.10/assets))
        self.gradients = nn.ModuleList(nn.Sequential(nn.Linear(assets, width), nn.Tanh(),
                                                     nn.Linear(width, assets)) for _ in range(steps-1))
        for model in self.gradients:
            nn.init.zeros_(model[-1].weight)
            nn.init.zeros_(model[-1].bias)

    def simulate(self, batch, generator):
        dt = 1/self.steps
        w = torch.randn((self.steps, batch, self.assets), generator=generator)*dt**0.5
        spot = torch.ones((batch, self.assets))
        value = self.initial_value.expand(batch)
        adjustment = (self.rate-self.volatility**2/2)*dt
        for step, dw in enumerate(w):
            delta = self.initial_gradient if step == 0 else self.initial_gradient + self.gradients[step-1](spot-1.)
            value = value * (1+self.rate*dt) + (delta*dw).sum(dim=1)
            spot = spot * torch.exp(adjustment + self.volatility*(dw @ self.correlation.T))
        payoff = (spot.mean(dim=1)-1.).clamp(min=0.)
        return value, payoff


def estimate(dimension, steps=18, epochs=650, batch=256, seed=115):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(seed)
    model = BasketSolver(dimension, steps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.008)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    for _ in range(epochs):
        values, target = model.simulate(batch, generator)
        loss = (values-target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
    with torch.no_grad():
        predicted, actual = model.simulate(4096, torch.Generator().manual_seed(seed+1))
        rmse = float((predicted-actual).square().mean().sqrt())*100
    return float(model.initial_value.detach())*100, rmse


def benchmark(dims, epochs, pairs):
    results = []
    for dimension in dims:
        started = perf_counter()
        price, terminal_rmse = estimate(dimension, epochs=epochs)
        seconds = perf_counter()-started
        baseline, se = basket_mc(dimension, pairs=pairs)
        results.append(dict(dimension=dimension, bsde=price, mc=baseline, mc_stderr=se, wall_seconds=seconds,
                            relative_error_vs_mc=abs(price-baseline)/baseline, terminal_rmse=terminal_rmse))
    grids = [101, 201, 401, 801]
    return dict(black_scholes=analytical_call(), crank_nicolson=crank_nicolson_call(),
                grid_sizes=grids, grid_prices=[crank_nicolson_call(nodes=n,steps=n) for n in grids],
                heston_control_variate=heston_mc(), antithetic_pairs=pairs, epochs=epochs, rows=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimensions', type=int, nargs='+', default=[1, 2, 5, 20, 50])
    parser.add_argument('--epochs', type=int, default=650)
    parser.add_argument('--pairs', type=int, default=500000)
    args = parser.parse_args()
    if min(args.dimensions) < 1 or args.epochs < 1 or args.pairs < 3:
        parser.error('Positive dimensions and training steps and at least three pairs are required.')
    print(json.dumps(benchmark(args.dimensions,args.epochs,args.pairs), indent=2, allow_nan=False))
