import unittest

import numpy as np

from statarb import fit_regimes, measure, prices, signal_path


class StudyTests(unittest.TestCase):
    def test_recovers_time_varying_beta(self):
        x, y, true_beta, _ = prices(length=850, seed=42)
        estimates = signal_path(x, y)
        self.assertLess(np.sqrt(np.nanmean((estimates.beta-true_beta)**2)), 0.05)

    def test_future_mutation_leaves_past_positions_and_probabilities_identical(self):
        x, y, *_ = prices(length=850)
        cut = 550
        reference = signal_path(x, y)
        perturbed = y.copy()
        perturbed[cut+1:] += 0.5*np.arange(len(y)-cut-1)
        counterfactual = signal_path(x, perturbed)
        for name in ['beta', 'innovation', 'exposure', 'probability_high_vol']:
            np.testing.assert_array_equal(getattr(reference, name)[:cut+1], getattr(counterfactual, name)[:cut+1])

    def test_high_variance_state_has_larger_emission_variance(self):
        rng = np.random.default_rng(42)
        variances, transition = fit_regimes(np.r_[rng.normal(0, 0.2, 160), rng.normal(0, 1, 160)])
        self.assertGreater(variances[1], variances[0])
        np.testing.assert_allclose(transition.sum(axis=1), 1)

    def test_fees_lower_return(self):
        x, y, *_ = prices(length=850)
        path = signal_path(x, y)
        gross = measure(x, y, path, commission_bps=0, half_spread_bps=0, borrow_rate=0)
        base = measure(x, y, path)
        self.assertGreater(gross['net_return'], base['net_return'])


if __name__ == '__main__':
    unittest.main()
