# Walk-forward equity signal study

Can a simple cross-sectional ranking model recover an injected return pattern after delayed execution and trading costs? This experiment uses a seeded panel of 12 synthetic assets with a common market shock and asset-specific return innovations. Each run compares a persistent scenario with a zero-persistence control generated from the same shocks.

## Run

Use Python 3.11 from this directory.

```sh
python -m pip install -r requirements.txt
python -B -m unittest -v
python -B study.py --output example-report.json
```

The fixture is generated in memory. The default seed is `42`. Pass `--seed` to evaluate another scenario pair. The JSON output records all refits and both strategies at every cost level.

## Experiment

1. At close `t`, compute each asset’s mean relative return over the five trailing sessions, including `t`. Fit a pooled linear slope to predict each asset’s relative return over the period from close `t+1` to close `t+2`. The first refit uses targets realized through its decision close. Later refits follow the same cutoff on an expanding window every 21 sessions.
2. Rank the predictions at close `t`. Allocate equally across the top three assets at close `t+1` under the assumed fill model and take the return at close `t+2`. Rebalance the equal-weight benchmark at the same closes. Compute traded notional from drifted holdings and deduct fees from portfolio value before applying the holding-period return. Each fold starts from cash and incurs an entry fee.
3. Split the realized return timeline into development (sessions 0–906), validation (907–1208) and final test (1209–1511). Keep the feature, model, refit schedule and allocation rule fixed across the evaluation. Earlier test outcomes become eligible for fitting only after they are observed, as they would in a walk-forward run.

The cost model applies a flat fee of 0, 5, 10 or 25 basis points to traded notional estimated using pre-fee portfolio value. Annualized metrics use 252 sessions per year and Sharpe uses a zero cash rate. The accounting test checks drift and cost deductions. The timing tests check the feature window and verify that changing future returns leaves an earlier fit and its prediction intact.

## Example test results

Total returns over the final 303 synthetic sessions with seed `42`. [Full JSON report](example-report.json)

| Scenario | Portfolio | 0 bps | 5 bps | 10 bps | 25 bps |
| --- | --- | ---: | ---: | ---: | ---: |
| Injected persistence | Signal | 77.08% | 63.69% | 51.31% | 19.48% |
| Injected persistence | Equal weight | 37.58% | 37.32% | 37.06% | 36.28% |
| Zero-persistence control | Signal | 37.82% | 23.76% | 11.13% | −19.57% |
| Zero-persistence control | Equal weight | 25.53% | 25.30% | 25.06% | 24.35% |

In the injected scenario the signal beats equal weight at 10 bps and trails it at 25 bps. In the no-persistence control, the signal beats equal weight before fees on this draw. That outcome illustrates why one realized equity curve is insufficient evidence of predictability. The data-generating process is deliberately simple and the trade model uses assumed fills. Market impact, liquidity constraints and real equity data remain outside this experiment.
