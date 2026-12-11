# Market validation

The tests use Coinbase Exchange trades aggregated into UTC candles, one level-3 BTC-USD snapshot and a Deribit BTC option quote snapshot. The results directory contains derived metrics and SHA-256 fingerprints of the captured inputs. The capture script fetches the source files into a directory of your choice.

## What I measured

| Project | Market check | Result |
| :--- | :--- | :--- |
| Order book | Load one Coinbase BTC-USD level-3 snapshot into the native book and aggregate it independently. | All 102,466 orders were accepted. The bid, ask, quantities at the touch and five-level imbalance matched. [Result](results/book.json) |
| Derivatives | Use a near-forward BTC call's mark volatility to price eight other Deribit calls at its expiry. Compare native prices with the closed form and the observed spread. | The largest native versus closed-form difference was 0.0000051 BTC. The flat-volatility prices fell outside all eight quoted spreads. [Result](results/pricing.json) |
| Two-asset pricing | Estimate BTC and ETH volatility and correlation from 90 daily returns. Price a one-month equal-notional basket on a 100-point scale. | The C++ two-dimensional grid gave 6.1154 points. The antithetic simulation gave 6.1148 with a 0.0066 point standard error. This measures agreement between models at market-calibrated inputs. [Result](results/pricing.json) |
| Execution | Run 71 twenty-minute BTC-USD episodes on 7 January 2025 using the preceding day for the volume profile. | AC-MPC had the lowest simulated 95% tail shortfall of the four policies at 17.76 bps. The frozen PPO policy had the lowest mean shortfall at −3.75 bps. [Result](results/execution.json) |
| Pairs | Screen six Coinbase USD products on 2024 data and run the fixed BTC/ETH comparison with VectorBT on 2025 data. | No pair passed the Holm-adjusted screen. The illustrative BTC/ETH rolling OLS, Kalman and Kalman/HMM replays returned −13.54%, −18.58% and −20.42% at 10 bps per dollar traded over 363 holding periods. [Result](results/pairs.json) |
| Spatiotemporal alpha | Four expanding folds across six Coinbase USD products with 362 held-out decisions. Use a full UTC bar between the signal close and modeled fill. | Mean RankIC was 0.0213 for LightGBM and −0.0002 for TCN-GAT. Each interval for the graph model's incremental RankIC included zero. All 16 portfolios had negative annualized Sharpe at 10 bps. [Ranking results](results/alpha_ablation.csv) · [Paired tests](results/paired_rank_ic.csv) · [Portfolios](results/portfolio_ablation.csv) · [Manifest](results/manifest.json) |

The daily universe is a fixed set of BTC, ETH, SOL, ADA, LTC and LINK USD books. It covers one venue and two calendar years. The order-book check verifies a point-in-time snapshot. Execution uses observed minute opening trades and volume with modeled spreads, depth, queue fills, fees and impact. The pairs replay charges an assumed 3% annual short-borrow drag and tests 10, 25 and 50 bps per dollar traded. The alpha study models open fills and turnover costs. The results cover the stated slices and assumptions.

## Reproduce

Use Python 3.12. Follow the individual project READMEs to install the research dependencies and build `fd_native` and `lob_py`. Put both native build directories on `PYTHONPATH`. Run from the repository root.

```bash
python market-validation/capture.py /path/to/source-data
python market-validation/run.py book /path/to/source-data /path/to/results/book.json
python market-validation/run.py pricing /path/to/source-data /path/to/results/pricing.json
python market-validation/run.py pairs /path/to/source-data /path/to/results/pairs.json
python market-validation/run.py execution /path/to/source-data /path/to/results/execution.json --checkpoint /path/to/fold-01.pt
python blueprint-work/spatiotemporal-alpha-research/scripts/run_full_study.py \
  --config blueprint-work/spatiotemporal-alpha-research/configs/coinbase.yaml \
  --coinbase-candles /path/to/source-data/daily.json --out /path/to/results/alpha
```

The execution project documents how to regenerate the frozen PPO checkpoint from synthetic training data. The fixed candle windows can be fetched again. The order book and option calls capture current snapshots and yield a new fingerprint each time.

[Coinbase Exchange candles](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-candles) · [Coinbase Exchange order book](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-book) · [Deribit option summaries](https://docs.deribit.com/api-reference/market-data/public-get_book_summary_by_currency) · [Deribit inverse options](https://support.deribit.com/hc/en-us/articles/31424939096093-Inverse-Options)
