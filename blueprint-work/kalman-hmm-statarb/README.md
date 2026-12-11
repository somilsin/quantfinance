# Kalman and HMM statistical arbitrage study

This simulated pairs study asks whether an estimated time-varying hedge ratio and a high-volatility gate improve a mean reversion strategy after costs. The same synthetic pair is used for a rolling OLS baseline, a Kalman hedge and a Kalman hedge with an HMM gate.

```console
python -m pip install numpy statsmodels
python -B -m unittest -v
python -B statarb.py --seed 42
```

The Kalman filter forms the entry z-score from the one-step prediction error and its variance. The HMM refits on trailing observations and computes filtered state probabilities. The strategy starts after a 250-session warmup. It calculates targets after observing the current close and measures exposure from the following close onward. The simulator charges commissions, half-spread and short borrow and closes at the end. The reported turnover is the absolute change in both legs per tested session.

| Seed 42 variant | Net return | Sharpe | Sortino | Calmar | Max drawdown | Average turnover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rolling OLS | -20.56% | -1.51 | -1.94 | -0.20 | -23.12% | 1.22% |
| Kalman | -6.09% | -0.45 | -0.63 | -0.14 | -9.10% | 21.59% |
| Kalman with HMM | -11.00% | -3.25 | -3.47 | -0.21 | -11.16% | 12.19% |

The hedge-ratio RMSE was 0.0399 on the same seeded fixture. The fixture starts with a constant hedge ratio during calibration before introducing a smooth shift. Perturbing future data leaves prior signals, estimates and probabilities exactly unchanged. The volatility gate reduced turnover while worsening net P&L relative to Kalman alone. None of these settings had a positive net result on this fixture.

`screener.py` runs an augmented Engle–Granger screen on a training slice, applies the Holm adjustment across candidate pairs and filters by the estimated AR(1) half-life. A test confirms that changing all later rows leaves selection unchanged. The main ablation deliberately holds the pair fixed so it can isolate the effect of the hedge and volatility filter.

The NumPy study above preserves the original seeded comparison. The [VectorBT replay](vectorbt_portfolio.py) uses shared cash, actual simulated order notionals, one-session-delayed fills and terminal liquidation. It marks each short leg and applies assumed borrow as a daily return adjustment outside VectorBT's cost-adjusted sizing. Zero-cost returns match the NumPy reference. Fee-bearing paths differ because VectorBT marks positions before rebalancing.

```bash
python -m pip install -r requirements-vectorbt.txt
python -B -m unittest -v
```

The historical test uses the 2024 Coinbase sample to screen six products and the 2025 sample to measure holdout replay. Its table includes estimated cost sensitivity for the fixed BTC/ETH comparison and identifies any pairs that cleared the training screen. [Market validation](../../market-validation/README.md)

[R. E. Kalman, *A New Approach to Linear Filtering and Prediction Problems*](https://cs-www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf)

[Engle and Granger, *Co-Integration and Error Correction: Representation, Estimation, and Testing*](https://www.jstor.org/stable/1913236)
