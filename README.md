# quantfinance

Quantitative finance research projects covering signal testing, point-in-time data, portfolio construction, derivatives and execution.

## Start here

- [Walk-forward equity signal study](signal-research/) tests a simple ranking model on synthetic returns with a delayed fill, a held-out period, a no-signal control and transaction costs. The project includes runnable code, tests and an example report.
- [European option pricing lab](projects/option-pricing-lab/) compares analytical Black–Scholes prices with antithetic Monte Carlo estimates. It reports simulation uncertainty and tests put-call parity, limiting cases and price monotonicity.

## Project roadmap

| Priority | Project | Core experiment | Evidence to ship |
| --- | --- | --- | --- |
| 1 | Signal research and backtesting | Compare a simple momentum or reversal signal with equal weight. Fit using walk-forward splits and freeze feature, label and execution rules before the final evaluation. | Timestamp audit, forward-only validation, final holdout results, gross and net returns, turnover, drawdown and cost sensitivity |
| 2 | Point-in-time data and factor replication | Build an as-of data panel and replicate one value, quality or momentum factor on a defined universe. Compare its construction and exposures with a published benchmark. | Source manifest, filing and revision tests, historical membership and delisting coverage, missing-data report and factor return reconciliation |
| 3 | Portfolio construction and risk | Compare equal weight with constrained minimum variance using sample and shrinkage covariance under the same return history and trading assumptions. | Out-of-sample volatility, concentration, turnover, drawdown, factor exposure, stress losses and solver feasibility checks |
| 4 | Derivatives pricing and hedging | Price European vanilla options with a closed-form benchmark and Monte Carlo. Extend the experiment to implied volatility and discrete delta hedging. | Price convergence, simulation errors, put-call parity, Greeks checks, volatility assumptions and hedge P&L under transaction costs |
| 5 | Market microstructure and execution | Replay order events for one venue and compare a time-weighted schedule with another schedule at the same order size and horizon. | Book reconstruction checks, implementation shortfall, fill rate, spread, adverse selection and sensitivity to latency, queue assumptions and impact |

## Research design and source material

- **Signals.** Keep overlapping labels out of train and evaluation boundaries. Record all model variants and reserve the final period before selection. Model commissions, spreads, slippage and impact separately when a data source supports each one. [Time-ordered splits](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) · [Bailey et al. on backtest overfitting](https://escholarship.org/uc/item/4w1110bb) · [Frazzini, Israel and Moskowitz on transaction costs](https://www.aqr.com/Insights/Research/Working-Paper/Trading-Costs-of-Asset-Pricing-Anomalies)
- **Data.** Join features by the time the information was available. Start with filing amendments or macro revisions to test as-of logic. A stock-level factor study also needs return data and a security master with historical coverage and suitable usage rights. [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [ALFRED vintages](https://alfred.stlouisfed.org/help/downloaddata) · [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/data_library.html)
- **Portfolio risk.** Use the same rebalance dates and constraints across estimators. Test sensitivity to the estimation window and document which constraints bind under stressed correlations. [Ledoit and Wolf on covariance estimation](https://www.ledoit.net/Well-conditioned2004.pdf)
- **Derivatives.** Begin with synthetic inputs where benchmark values are known. Add market calibration when permitted option quotes are available and record quote timestamps, bid-ask spreads and filters. [Black and Scholes](https://www.journals.uchicago.edu/doi/10.1086/260062)
- **Execution.** Use simulated or permitted exchange sample data. Measure fills against the arrival midprice and disclose assumptions about queue position and hidden liquidity. [Nasdaq TotalView-ITCH specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf) · [Almgren and Chriss on optimal execution](https://doi.org/10.21314/JOR.2001.041)

## What each project should include

- A research question, baseline, experiment design and the conditions under which the result fails.
- A reproducible run command with pinned dependencies, fixed seeds and data provenance. Keep distributable fixtures small and document how to obtain other inputs.
- Tests for timing and accounting or a numerical benchmark where appropriate. Include a machine-readable result and a short interpretation with the limits of the evidence.
