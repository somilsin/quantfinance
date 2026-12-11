# Optimal execution with model predictive control and risk-sensitive PPO

Compare TWAP, forecast VWAP, receding-horizon Almgren–Chriss and a PPO policy with a CVaR penalty. The simulator models spread, temporary and permanent impact, passive fills and a terminal inventory sweep. All orders are simulated.

```console
python -m pip install -e ".[test]"
python -m pytest
python scripts/train_ppo.py --folds 2 --output checkpoints
python scripts/run_benchmark.py checkpoints/fold-01.pt checkpoints/fold-02.pt --json results/synthetic-benchmark.json
```

The training command regenerates the model checkpoint files. The [verified benchmark output](results/synthetic-benchmark.json) contains implementation shortfall mean and dispersion, empirical 95% CVaR, Sharpe of paired savings against TWAP and fill rates. Each row uses 100 held-out simulated episodes. The two folds use expanding historical training, separate validation and disjoint test ranges. The result does not measure performance on exchange data.

| High-volatility test | TWAP mean IS | PPO mean IS | AC-MPC 95% CVaR | PPO 95% CVaR |
| --- | ---: | ---: | ---: | ---: |
| Fold 1 | 0.27 bps | -3.85 bps | 43.21 bps | 48.80 bps |
| Fold 2 | 9.94 bps | 4.17 bps | 44.37 bps | 48.24 bps |

PPO reduced mean shortfall and 95% CVaR versus TWAP in all six fold and regime pairs. AC-MPC had lower high-volatility tail shortfall than PPO in both folds. The comparison illustrates how mean and tail objectives can favour different policies on the same simulated data.

The Python 3.12 suite checks the Gymnasium environment contract and runs the same synthetic order replay twice through NautilusTrader 1.222.0. It checks deterministic fills, taker fees and implementation shortfall. The Docker workflow builds the image and runs its test suite with the container network disabled. [Docker workflow runs](https://github.com/somilsin/quantfinance/actions/workflows/execution-docker.yml)

```bash
docker build -t quantfinance-execution .
docker run --rm --network none quantfinance-execution
```

In the historical experiment the simulator uses Coinbase minute openings and traded volume. It models spread, depth, queue fills and impact around those observations. [Coinbase execution replay](../../market-validation/README.md)

[Almgren and Chriss, *Optimal Execution of Portfolio Transactions*](https://static1.squarespace.com/static/5df018ec4c9d61288094246c/t/5e39db229a16b072d97fce9b/1580849954431/Optimal%2BExecution%2Bof%2BPortfolio%2BTransaction%2B_%2BAlmgren%26Chriss%2B1999.pdf)
