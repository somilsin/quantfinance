# Quantitative finance portfolio blueprints

Five independent projects explore the quantitative development, execution and research tracks. Each project contains its own setup, experiment and status. The original two starter labs remain available from the [main README](../README.md).

| Project | Research question |
| --- | --- |
| [Limit order book and replay](lockfree-l2-lob/README.md) | Can a fixed-point market-data replay maintain deterministic book state while using bounded hot-path data structures? |
| [Deep BSDE derivatives pricer](deep-bsde-pricer/README.md) | How does a trained basket pricer compare with a Monte Carlo reference as the number of assets increases? |
| [Optimal execution](mpc-rl-execution/README.md) | How do inventory execution policies compare on cost and tail risk across simulated conditions? |
| [Kalman and HMM statistical arbitrage](kalman-hmm-statarb/README.md) | Does a causal volatility gate improve a dynamic hedge after realistic transaction costs? |
| [Spatiotemporal alpha and portfolio construction](spatiotemporal-alpha-research/README.md) | Does cross-asset attention improve ranking and net returns when model validation and turnover are constrained? |

Experiments in this branch use simulated or illustrative data. Read each project’s acceptance status before interpreting results. Observed limitations and failed comparisons are included alongside the measured results.
