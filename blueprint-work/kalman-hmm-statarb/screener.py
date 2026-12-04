"""Training-window-only pair screening using augmented Engle–Granger tests."""

from itertools import combinations
from math import log

import numpy as np
from statsmodels.tsa.stattools import coint


def screen(price_panel, train_end, minimum_half_life=1.0, maximum_half_life=30.0, alpha=0.05):
    panel = np.asarray(price_panel, dtype=float)
    if panel.ndim != 2 or not 75 <= train_end <= len(panel):
        raise ValueError('Use a two-dimensional panel and at least 75 training rows.')
    training = panel[:train_end]
    if not np.isfinite(training).all() or np.any(training <= 0):
        raise ValueError('Training prices must be finite and positive.')
    candidates = []
    for left, right in combinations(range(training.shape[1]), 2):
        x, y = training[:, left], training[:, right]
        if np.std(x) == 0 or np.std(y) == 0:
            continue
        _, p_value, _ = coint(y, x, trend='c', autolag='aic')
        if not np.isfinite(p_value):
            continue
        design = np.c_[np.ones(len(x)), x]
        residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
        lag = np.c_[np.ones(len(x)-1), residual[:-1]]
        phi = float(np.linalg.lstsq(lag, residual[1:], rcond=None)[0][1])
        half_life = log(0.5)/log(phi) if 0 < phi < 1 else float('inf')
        candidates.append((float(p_value), left, right, half_life))

    candidates.sort()
    # Holm's step-down adjustment controls the familywise rejection rate under dependence.
    selected = []
    adjusted = 0.
    for rank, (p_value, left, right, half_life) in enumerate(candidates):
        adjusted = max(adjusted, min(1., (len(candidates)-rank)*p_value))
        if adjusted > alpha:
            break
        if minimum_half_life <= half_life <= maximum_half_life:
            selected.append(dict(x=left, y=right, raw_p=p_value, adjusted_p=adjusted, half_life=half_life))
    return selected
