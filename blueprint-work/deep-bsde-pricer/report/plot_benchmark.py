"""Generate fixed-size vector figures from a previously recorded benchmark."""

from pathlib import Path
import json

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


report = Path(__file__).resolve().parent
result = json.loads((report.parent/'benchmark.json').read_text(encoding='utf-8-sig'))
figures = report/'figures'
figures.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'svg.fonttype': 'none', 'svg.hashsalt': 'basket-pricing-benchmark'})

fig, ax = plt.subplots(figsize=(5.6, 3.4), layout='constrained')
nodes = result['grid_sizes']
errors = [abs(p-result['black_scholes']) for p in result['grid_prices']]
ax.loglog(nodes, errors, 'o-', color='#205387', label='Observed grid error')
ax.loglog(nodes, [errors[0]*(nodes[0]/n)**2 for n in nodes], '--', color='#69747e', label='Second-order guide')
ax.set(xlabel='Log-price grid nodes', ylabel='Absolute error vs analytic call', title='Crank–Nicolson grid refinement')
ax.grid(alpha=0.23, which='both')
ax.legend(frameon=False)
fig.savefig(figures/'fd-convergence.svg', metadata={'Date': None})
plt.close(fig)

fig, (error_axis, time_axis) = plt.subplots(2, 1, figsize=(5.6, 5.0), layout='constrained')
dims = [row['dimension'] for row in result['rows']]
error_axis.plot(dims, [100*row['relative_error_vs_mc'] for row in result['rows']], 'o-', color='#205387')
error_axis.axhline(0.5, linestyle='--', color='#a75732', label='0.5% reference')
error_axis.set(ylabel='Absolute difference vs MC (%)', title='Deep BSDE arithmetic basket benchmark')
error_axis.legend(frameon=False)
time_axis.plot(dims, [row['wall_seconds'] for row in result['rows']], 's-', color='#205387')
time_axis.set(xlabel='Number of underlying assets', ylabel='Training time (s)')
for axis in (error_axis, time_axis):
    axis.set_xscale('log')
    axis.set_xticks(dims, dims)
    axis.grid(alpha=0.23, which='both')
fig.savefig(figures/'dimension-scaling.svg', metadata={'Date': None})
plt.close(fig)
