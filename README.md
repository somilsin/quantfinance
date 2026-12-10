<div align="center">

# 📈 Quantitative Finance

### From pricing models to trading experiments

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&weight=500&size=22&pause=1000&color=58A6FF&center=true&vCenter=true&width=900&lines=From%20pricing%20models%20to%20trading%20experiments;Learn+it.+Build+it.+Explain+it." alt="From pricing models to trading experiments" />

<p>
<img src="https://img.shields.io/badge/Quantitative%20Finance-6E40C9?style=for-the-badge" alt="Quantitative Finance" />
<img src="https://img.shields.io/badge/Maintained%20by%20Somil%20Singh-58A6FF?style=for-the-badge&logo=github&logoColor=white" alt="Maintained by Somil Singh" />

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge" alt="Python" />
<img src="https://img.shields.io/badge/C%2B%2B-00599C?style=for-the-badge" alt="C++" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge" alt="PyTorch" />
</p>

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/somil-singh)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:somils@andrew.cmu.edu)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Skywalkerlyzv)
[![Medium](https://img.shields.io/badge/Medium-000000?style=for-the-badge&logo=medium&logoColor=white)](https://medium.com/@thesomilsinghofficial)
[![Substack](https://img.shields.io/badge/Substack-FF6719?style=for-the-badge&logo=substack&logoColor=white)](https://thesomilsingh.substack.com/)

[Open this project](https://github.com/somilsin/quantfinance) · [My GitHub](https://github.com/somilsin) · [Main Portfolio](https://somilsin.github.io/Artificial-Intelligence/portfolio/)

</div>

---

## 📖 About This Repository

I use this repo to work through questions I have about pricing, trading and portfolio risk. I start with a simple baseline and see what changes when I add a model or count the cost of trading.

---

## 🚀 Key Implementations

* I compare pricing models with analytical and simulation benchmarks.
* I replay order events and test how execution policies trade off cost and tail risk.
* I test signals and portfolios on held-out data after simulated costs.

---

## 🎓 Project Guide

| Project | What I'm testing |
| :--- | :--- |
| [Walk-forward equity signals](signal-research/README.md) | A ranking signal against a no-signal control with delayed fills and trading costs. |
| [European option pricing](projects/option-pricing-lab/README.md) | Black–Scholes against antithetic Monte Carlo with error estimates. |
| [Limit order book](https://github.com/somilsin/quantfinance/blob/portfolio-blueprints/blueprint-work/lockfree-l2-lob/README.md) | A C++20 order book and deterministic replay of synthetic order events. |
| [Deep BSDE pricing](https://github.com/somilsin/quantfinance/blob/portfolio-blueprints/blueprint-work/deep-bsde-pricer/README.md) | A basket option pricer checked against Monte Carlo across basket sizes. |
| [Optimal execution](https://github.com/somilsin/quantfinance/blob/portfolio-blueprints/blueprint-work/mpc-rl-execution/README.md) | TWAP, VWAP, model predictive control and PPO compared on shortfall and tail risk. |
| [Kalman and HMM pairs study](https://github.com/somilsin/quantfinance/blob/portfolio-blueprints/blueprint-work/kalman-hmm-statarb/README.md) | A dynamic hedge and volatility filter compared after costs. |
| [Spatiotemporal alpha](https://github.com/somilsin/quantfinance/blob/portfolio-blueprints/blueprint-work/spatiotemporal-alpha-research/README.md) | A graph model and simpler baselines tested with turnover limits. |

---

## 🛠️ Tech Stack

<p align="center">
<img src="https://skillicons.dev/icons?i=python,cpp,pytorch&theme=dark" alt="Python, C++, PyTorch" />
</p>

`Python` · `C++20` · `PyTorch`

---

## ⚙️ Getting Started

```bash
git clone https://github.com/somilsin/quantfinance.git
cd quantfinance
```

The first two labs are on `main`. Run `git switch portfolio-blueprints` for the five deeper builds. Each project has its own setup and run commands.

---

## 📊 Results and Notes

In my simulated runs the HMM filter cut turnover and worsened net return. The graph model ranked returns worse than the temporal baseline. I kept those results alongside the setup, outputs and open checks.

---

## 📚 References and Credit

I link the papers and data sources I used in each project and keep the next experiments in my [research roadmap](RESEARCH.md).

---

<div align="center">

### Get In Touch

If you'd like to talk about the experiments, you can reach me on [LinkedIn](https://linkedin.com/in/somil-singh).

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/somil-singh)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:somils@andrew.cmu.edu)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/Skywalkerlyzv)
[![Medium](https://img.shields.io/badge/Medium-000000?style=for-the-badge&logo=medium&logoColor=white)](https://medium.com/@thesomilsinghofficial)
[![Substack](https://img.shields.io/badge/Substack-FF6719?style=for-the-badge&logo=substack&logoColor=white)](https://thesomilsingh.substack.com/)

*Thanks for stopping by!*

</div>
