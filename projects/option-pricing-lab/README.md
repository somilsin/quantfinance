# European option pricing lab

Compare a closed-form European option price against discounted Monte Carlo payoffs under the same risk-neutral stock dynamics. The comparison isolates sampling error because the simulation draws the terminal price directly from the assumed lognormal distribution.

```console
python -m unittest -v
python pricing.py --spot 100 --strike 100 --years 1 --rate 0.05 --volatility 0.20 --pairs 1000 10000 100000 --seed 2027
```

There are no external dependencies. Volatility, continuously compounded rates and dividend yields are entered as decimals. The experiment uses illustrative contract inputs and no market quotes.

| Antithetic pairs | Simulated call | Standard error | 95% interval |
| ---: | ---: | ---: | ---: |
| 1,000 | 10.1334 | 0.2320 | [9.6788, 10.5881] |
| 10,000 | 10.3605 | 0.0742 | [10.2152, 10.5059] |
| 100,000 | 10.4141 | 0.0232 | [10.3685, 10.4596] |

The analytic call is 10.4506 and the put is 5.5735. The parity residual is zero to the precision shown. Each estimator observation is the average payoff from a pair of opposite shocks. The standard error is computed across independent pair averages. These runs share a seed and the shorter runs reuse the beginning of the longer runs. Three intervals from one nested run are insufficient to evaluate coverage.

The six tests cover analytic benchmarks, dividend-adjusted put-call parity, expiry, deterministic volatility, price monotonicity, reproducibility and invalid inputs. The model assumes constant parameters and European exercise. A market calibration study would require independent option quotes and additional assumptions about bid-ask spreads and volatility.

Sources: [Black and Scholes, *The Pricing of Options and Corporate Liabilities*](https://www.journals.uchicago.edu/doi/10.1086/260062) and [MIT 18.642, *Topics in Mathematics with Applications in Finance*](https://ocw.mit.edu/courses/18-642-topics-in-mathematics-with-applications-in-finance-fall-2024/).
