"""Causal temporal splits and cross-sectional diagnostics."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    test: np.ndarray


def walk_forward(first, stop, min_train, folds, horizon, embargo):
    """Require every training label to end strictly before the pre-test embargo.

    A sample at t has a closed label interval ending at t + horizon. Only
    training observations preceding the test block are ever eligible.
    """
    if not (0 <= first < stop and min_train >= 2 and folds >= 1 and horizon >= 1 and embargo >= 0):
        raise ValueError("Invalid walk-forward design.")
    first_test = first + min_train + horizon + embargo
    if stop - first_test < folds:
        raise ValueError("Insufficient dates for the requested walk-forward folds.")
    for test in np.array_split(np.arange(first_test, stop), folds):
        train_end = test[0] - embargo - horizon
        yield Fold(np.arange(first, train_end), test)


def _correlation(left, right):
    left = left - left.mean()
    right = right - right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator > 0 else np.nan


def daily_metrics(scores, outcomes):
    if scores.ndim != 2 or scores.shape != outcomes.shape or scores.shape[1] < 5:
        raise ValueError("Daily metrics need matching date/asset panels and at least five assets.")
    ic, rank_ic, spread = np.full((3, len(scores)), np.nan)
    for day, (signal, target) in enumerate(zip(scores, outcomes)):
        usable = np.isfinite(signal) & np.isfinite(target)
        signal, target = signal[usable], target[usable]
        if len(signal) < 5 or np.ptp(signal) == 0:
            continue
        ic[day] = _correlation(signal, target)
        rank_ic[day] = _correlation(rankdata(signal), rankdata(target))
        groups = np.array_split(np.argsort(signal, kind="stable"), 5)
        spread[day] = target[groups[-1]].mean() - target[groups[0]].mean()
    return ic, rank_ic, spread


def information_ratio(values):
    values = values[np.isfinite(values)]
    return period_sharpe(values)


def period_sharpe(returns):
    if len(returns) < 2:
        return np.nan
    deviation = np.std(returns, ddof=1)
    return float(np.mean(returns) / deviation) if deviation > 0 else np.nan


def expected_max_sharpe(trials, variance):
    """Bailey and López de Prado (2014), equations 1 and 2, in daily units."""
    if trials < 1 or not np.isfinite(variance) or variance < 0:
        raise ValueError("Require at least one trial and finite nonnegative Sharpe variance.")
    if trials == 1:
        return 0.0
    gamma = np.euler_gamma
    return float(np.sqrt(variance) * (
        (1 - gamma) * norm.isf(1 / trials) + gamma * norm.isf(1 / (trials * np.e))
    ))


def sharpe_probability(observed, benchmark, sample_size, skewness, kurtosis_non_excess):
    if sample_size < 2:
        return np.nan, np.nan
    correction = 1 - skewness * observed + (kurtosis_non_excess - 1) * observed**2 / 4
    if not np.isfinite(correction) or correction <= 0:
        return np.nan, np.nan
    statistic = (observed - benchmark) * np.sqrt(sample_size - 1) / np.sqrt(correction)
    return float(norm.cdf(statistic)), float(norm.sf(statistic))


def deflated_sharpe(returns, trials, trial_sharpe_variance):
    returns = np.asarray(returns)
    benchmark = expected_max_sharpe(trials, trial_sharpe_variance)
    observed = period_sharpe(returns)
    if len(returns) < 4 or not np.isfinite(observed):
        return np.nan, np.nan
    return sharpe_probability(
        observed, benchmark, len(returns), skew(returns, bias=False),
        kurtosis(returns, fisher=False, bias=False),
    )


def paired_block_test(candidate, baseline, length, repetitions, seed):
    """Circular moving-block percentile CI and one-sided centered-null p-value."""
    differences = np.asarray(candidate) - np.asarray(baseline)
    if differences.ndim != 1 or not 1 <= length <= len(differences) or repetitions < 100:
        raise ValueError("Invalid block test dimensions.")
    if not np.isfinite(differences).all():
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(differences), size=(repetitions, int(np.ceil(len(differences) / length))))
    blocks = (starts[:, :, None] + np.arange(length)) % len(differences)
    indices = blocks.reshape(repetitions, -1)[:, :len(differences)]
    bootstrapped = differences[indices].mean(axis=1)
    observed = differences.mean()
    low, high = np.quantile(bootstrapped, [0.025, 0.975])
    p_value = (1 + np.count_nonzero(bootstrapped - observed >= observed)) / (repetitions + 1)
    return float(observed), float(low), float(high), float(p_value)
