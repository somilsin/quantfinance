"""European option benchmarks under the Black–Scholes–Merton assumptions."""

import argparse
from dataclasses import asdict, dataclass
import json
from math import exp, isfinite, log, sqrt
from random import Random
from statistics import NormalDist, mean, stdev
from typing import Literal


Kind = Literal['call', 'put']
NORMAL = NormalDist()


@dataclass(frozen=True)
class Market:
    spot: float
    strike: float
    years: float
    rate: float
    volatility: float
    dividend_yield: float = 0.0

    def __post_init__(self):
        if not all(isfinite(value) for value in asdict(self).values()):
            raise ValueError('All market inputs must be finite.')
        if self.spot <= 0 or self.strike <= 0:
            raise ValueError('Spot and strike must be positive.')
        if self.years < 0 or self.volatility < 0:
            raise ValueError('Time and volatility must be nonnegative.')


@dataclass(frozen=True)
class Estimate:
    price: float
    standard_error: float
    ci95_lower: float
    ci95_upper: float
    independent_pairs: int


def payoff(terminal_spot: float, strike: float, kind: Kind) -> float:
    if kind == 'call':
        return max(terminal_spot - strike, 0.0)
    if kind == 'put':
        return max(strike - terminal_spot, 0.0)
    raise ValueError('Kind must be call or put.')


def black_scholes(market: Market, kind: Kind) -> float:
    spot, strike, years = market.spot, market.strike, market.years
    rate, sigma, dividend = market.rate, market.volatility, market.dividend_yield
    if years == 0 or sigma == 0:
        return exp(-rate * years) * payoff(spot * exp((rate - dividend) * years), strike, kind)

    diffusion = sigma * sqrt(years)
    d1 = (log(spot / strike) + (rate - dividend + sigma**2 / 2) * years) / diffusion
    d2 = d1 - diffusion
    discounted_spot = spot * exp(-dividend * years)
    discounted_strike = strike * exp(-rate * years)
    if kind == 'call':
        return discounted_spot * NORMAL.cdf(d1) - discounted_strike * NORMAL.cdf(d2)
    if kind == 'put':
        return discounted_strike * NORMAL.cdf(-d2) - discounted_spot * NORMAL.cdf(-d1)
    raise ValueError('Kind must be call or put.')


def monte_carlo(market: Market, kind: Kind, pairs: int, seed: int) -> Estimate:
    if pairs < 2:
        raise ValueError('At least two independent antithetic pairs are required.')
    random = Random(seed)
    discount = exp(-market.rate * market.years)
    drift = (market.rate - market.dividend_yield - market.volatility**2 / 2) * market.years
    diffusion = market.volatility * sqrt(market.years)
    forward_factor = market.spot * exp(drift)
    observations = []

    for _ in range(pairs):
        shock = diffusion * random.gauss(0, 1)
        positive = payoff(forward_factor * exp(shock), market.strike, kind)
        negative = payoff(forward_factor * exp(-shock), market.strike, kind)
        observations.append(discount * (positive + negative) / 2)

    price = mean(observations)
    error = stdev(observations) / sqrt(pairs)
    margin = NORMAL.inv_cdf(0.975) * error
    return Estimate(price, error, price - margin, price + margin, pairs)


def report(market: Market, pair_counts: list[int], seed: int) -> dict:
    call = black_scholes(market, 'call')
    put = black_scholes(market, 'put')
    parity_rhs = market.spot * exp(-market.dividend_yield * market.years)
    parity_rhs -= market.strike * exp(-market.rate * market.years)
    estimates = []
    for pairs in pair_counts:
        estimate = monte_carlo(market, 'call', pairs, seed)
        row = asdict(estimate)
        row['absolute_error_vs_analytic'] = abs(call - estimate.price)
        row['analytic_in_ci95'] = estimate.ci95_lower <= call <= estimate.ci95_upper
        estimates.append(row)
    return {
        'market_inputs': asdict(market),
        'seed': seed,
        'analytic_call': call,
        'analytic_put': put,
        'parity_residual': call - put - parity_rhs,
        'monte_carlo_call': estimates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spot', type=float, default=100)
    parser.add_argument('--strike', type=float, default=100)
    parser.add_argument('--years', type=float, default=1)
    parser.add_argument('--rate', type=float, default=0.05)
    parser.add_argument('--volatility', type=float, default=0.20)
    parser.add_argument('--dividend-yield', type=float, default=0)
    parser.add_argument('--pairs', type=int, nargs='+', default=[1000, 10000, 100000])
    parser.add_argument('--seed', type=int, default=2027)
    args = parser.parse_args()
    market = Market(args.spot, args.strike, args.years, args.rate, args.volatility, args.dividend_yield)
    print(json.dumps(report(market, args.pairs, args.seed), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
