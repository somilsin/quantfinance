# Deep BSDE derivatives pricing

A PyTorch solver estimates the value of an arithmetic basket call under correlated geometric Brownian motion. One trainable network per time step estimates the exposure to the independent Brownian shocks. Training minimizes the squared difference between terminal simulated value and the payoff. Analytic Black–Scholes, one-dimensional Crank–Nicolson and antithetic Monte Carlo serve as numerical reference points. Heston Monte Carlo is a separate experiment with full truncation and a coupled Black–Scholes control variate.

```console
python -m pip install numpy scipy torch matplotlib
python -B -m unittest -v
python -B deep_bsde.py > benchmark.json
python -B report/plot_benchmark.py
```

## Measured synthetic benchmark

The run used 650 training steps and 500,000 antithetic pairs per dimension. The contract has spot and strike 100, expiry one year, rate 4%, volatility 20% and off-diagonal correlation 0.25. Timing is CPU model training and terminal evaluation on the local host. The Monte Carlo standard errors are estimated from the pair averages.

| Assets | Deep BSDE | Monte Carlo | MC standard error | Absolute difference |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 9.95911 | 9.91499 | 0.01045 | 0.4450% |
| 2 | 8.34692 | 8.34590 | 0.00787 | 0.0123% |
| 5 | 7.16293 | 7.17452 | 0.00600 | 0.1615% |
| 20 | 6.44898 | 6.46220 | 0.00486 | 0.2046% |
| 50 | 6.31444 | 6.29825 | 0.00461 | 0.2571% |

The 1D analytic call is 9.92505 and the default finite-difference value is 9.92774. The benchmark is a single seeded training run. It does not estimate the distribution of training error. Six tests cover deterministic BSDE propagation, seeded 1D training against the analytic price, grid refinement, a barrier price bound, Monte Carlo agreement and the constant-variance limit of the Heston control experiment.

- [Finite-difference convergence](report/figures/fd-convergence.svg)
- [Dimension benchmark](report/figures/dimension-scaling.svg)
- [Numerical derivation](report/derivations.tex)

## Native finite differences

`fd_native` provides C++20 Crank–Nicolson pricing for the one-asset European vanilla and up-and-out calls. It also solves the equal-weight arithmetic two-asset basket call with Douglas ADI in log prices. The two diffusion directions use tridiagonal implicit solves and the mixed derivative is explicit. The basket boundary fixes one asset to its risk-neutral forward at the edge and values the resulting one-asset call. Use grid refinement for each new contract family.

```bash
python -m pip install numpy scipy torch pybind11 QuantLib
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --config Release
PYTHONPATH="$PWD/build" python -B -m unittest -v
```

With a multi-config generator, add `build/Release` to `PYTHONPATH` for the last command. All 11 tests passed with the native module and QuantLib on Python 3.12. Native 1D prices agreed with SciPy to nine decimal places across the tested vanilla and barrier cases. The refined basket grid agreed with antithetic Monte Carlo and reduced to the Black–Scholes call in the equal-asset perfect-correlation case. [Deribit quote comparison and market-calibrated basket](../../market-validation/README.md)

[Han, Jentzen and E, *Solving high-dimensional partial differential equations using deep learning*](https://doi.org/10.1073/pnas.1718942115)
