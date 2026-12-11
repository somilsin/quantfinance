# Spatio-Temporal Alpha Research

This project evaluates whether cross-asset graph attention improves daily return ranks and whether any improvement survives constrained trading. The checked run uses a seeded synthetic universe of 15 assets across 360 business-day observations. Its four expanding folds produced 198 held-out forecasts per model. [Run manifest](paper/results/manifest.json)

## Reproduce the study

```sh
python -m pip install -e ".[full,test]"
python -m pytest -q
python scripts/run_full_study.py --out paper/results-full
```

The declared package target is Python 3.12 or later. The commands above run the full synthetic model and portfolio comparison with LightGBM, SHAP and Riskfolio-Lib. For Qlib's Alpha158 features, supply a local daily provider with an adjusted OHLCV and VWAP history, an explicit instrument list and a date range. For example, replace the illustrative instrument identifiers with those in your provider.

```sh
python scripts/run_full_study.py --qlib-provider /path/to/local/qlib/provider \
  --instruments SYMBOL_A SYMBOL_B SYMBOL_C SYMBOL_D SYMBOL_E \
  --start 2019-01-01 --end 2024-12-31 --region us --out paper/results-qlib
```

The Qlib adapter requires a balanced panel. A present-day static universe may introduce survivorship bias. Use a historical universe with known membership and treat any filtered panel as a separate dataset. The adapter does not download data.

For the checked local run without Qlib or Riskfolio-Lib, install the base dependencies, then run:

```sh
python scripts/run_full_study.py --portable --out paper/results
```

Portable mode always uses the SciPy portfolio path and records any missing LightGBM or SHAP package in the manifest. The checked run used Python 3.9 and the preinstalled NumPy, SciPy, pandas and PyTorch libraries directly from source. Use a fresh output directory for each experiment. The optional integrations are never substituted in the standard run when their packages are unavailable.

On Python 3.12 all 17 tests passed. A reduced synthetic integration run completed with LightGBM, SHAP and the Riskfolio-Lib backend. It exported four model variants across four portfolio methods over 15 held-out dates. A separate local Qlib fixture loaded 360 asset-days and the 158 Alpha158 features. The benchmark table below remains the original portable run.

## Design

The Coinbase workflow accepts the complete daily candle panel captured by the portfolio's market validation script. Its decision uses a completed UTC bucket and waits one full bucket before the modeled open fill. Labels, systematic risk inputs and portfolio executions keep that boundary explicit. Use `--coinbase-candles /path/to/daily.json --config configs/coinbase.yaml` with a fresh output directory. [Historical results and data provenance](../../market-validation/README.md)

- Daily features include return ranks, rolling volatility, relative volume and candle-based measures. The optional Qlib provider adds its Alpha158 expressions. Completed observations through the decision timestamp feed the features and the trailing correlation graph. Each fold fits scalers and models on its training samples.
- The split excludes any training label that ends on or after the start of the embargo. The default has a one-session target and five intervening sessions between the last eligible training label and the beginning of the next test block. Test blocks run consecutively. The self-edge TCN controls for architecture and training choices in the graph ablation.
- Each simulation starts from an equal-weight position. The cap applies to the sum of absolute trades versus drifted pre-trade weights. The portable MVO and CDaR methods solve directly under that cap. NCO and equal-weight Top-K construct targets which are projected onto the feasible set. The Riskfolio-Lib path likewise projects each native target using the exact total cap, since Riskfolio-Lib's built-in turnover option caps individual position moves. [Riskfolio-Lib implementation](https://github.com/dcajasn/Riskfolio-Lib/blob/master/riskfolio/src/Portfolio.py)
- Each decision holds the resulting portfolio for one observation interval. Costs of 5, 10 or 20 basis points per dollar traded are deducted before the holding return. The daily-bar simulation assumes a frictionless decision and execution boundary apart from the stated cost. A real-market study would require independently timestamped observations, executable order prices, delayed fills and a market impact model.
- Diagnostics include daily Pearson IC, RankIC, unannualized ICIR, the Q5-minus-Q1 forward return and regime-conditioned IC decay. Incremental RankIC uses a paired circular block bootstrap with 10-session blocks. The nominal one-sided p-values have a Bonferroni adjustment across the three planned comparisons. Deflated Sharpe uses daily units, skew, non-excess kurtosis and cross-trial Sharpe variance within each cost level. The models and portfolios share observations, so the nominal trial count is an independence assumption and the reported DSR tail probabilities are descriptive. [Bailey and López de Prado](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)

## Checked synthetic results

| Model | Mean RankIC | Top-K gross Sharpe | Top-K Sharpe at 10 bps |
|---|---:|---:|---:|
| Ridge | 0.0089 | 0.277 | −0.167 |
| TCN | −0.0017 | 0.140 | −0.310 |
| TCN-GAT | −0.0339 | 0.125 | −0.330 |

TCN-GAT had lower RankIC than the self-edge TCN by 0.0322, with a pointwise 95% block-bootstrap interval of [−0.0520, −0.0135]. Top-K gross Sharpe was positive for all three models and turned negative at 10 bps. The simulated TCN-GAT mean-variance portfolio had an annualized Sharpe of 0.632 at 10 bps with a nominal DSR tail probability of 0.466. The synthetic design and single seed limit conclusions about markets and model rankings. [Alpha comparison](paper/results/alpha_ablation.csv) · [Paired tests](paper/results/paired_rank_ic.csv) · [Portfolio comparison](paper/results/portfolio_ablation.csv)

The repository includes the summary tables, figure and fold provenance. The portable command above regenerates the complete audit trail locally, including `daily_alpha.csv`, `daily_portfolio.csv` and `weights.csv`. The daily portfolio records contain the gross and net returns and the L1 turnover at each cost level. The weights records contain every asset's target weight by date, model and portfolio method.

Compile the two-column research note from `paper/` using `tectonic research_note.tex` or `pdflatex research_note.tex`. The Tectonic build produced two pages. The table and figure were checked in the rendered PDF. [Research note source](paper/research_note.tex) · [Figure](paper/results/out_of_sample.png)
