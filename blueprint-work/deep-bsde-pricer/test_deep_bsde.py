import unittest

import torch

from deep_bsde import BasketSolver, estimate
from numerics import analytical_call


class DeepBSDESolverTests(unittest.TestCase):
    def test_zero_noise_and_zero_rate_propagates_the_initial_value(self):
        model = BasketSolver(assets=2, steps=4, rate=0., volatility=0.)
        with torch.no_grad():
            model.initial_gradient.zero_()
            estimated, payoff = model.simulate(12, torch.Generator().manual_seed(1))
            torch.testing.assert_close(estimated, model.initial_value.expand(12))
            torch.testing.assert_close(payoff, torch.zeros(12))

    def test_seeded_training_matches_analytic_one_dimensional_price(self):
        estimate_1d, terminal_rmse = estimate(1)
        exact = analytical_call()
        self.assertLess(abs(estimate_1d-exact)/exact, 0.008)
        self.assertGreater(terminal_rmse, 0.)


if __name__ == '__main__':
    unittest.main()
