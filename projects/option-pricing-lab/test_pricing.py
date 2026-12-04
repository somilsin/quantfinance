from math import exp
import unittest

from pricing import Market, black_scholes, monte_carlo, report


class PricingTests(unittest.TestCase):
    def setUp(self):
        self.market = Market(100, 100, 1, 0.05, 0.20)

    def test_analytic_benchmark(self):
        self.assertAlmostEqual(black_scholes(self.market, 'call'), 10.450583572185565)
        self.assertAlmostEqual(black_scholes(self.market, 'put'), 5.573526022256971)

    def test_dividend_adjusted_parity(self):
        market = Market(95, 100, 0.75, 0.03, 0.22, 0.02)
        self.assertAlmostEqual(report(market, [30], 1)['parity_residual'], 0)

    def test_expiry_and_zero_volatility(self):
        expiry = Market(110, 100, 0, 0.05, 0.20)
        deterministic = Market(110, 100, 1, 0.05, 0)
        self.assertEqual(black_scholes(expiry, 'call'), 10)
        self.assertEqual(black_scholes(expiry, 'put'), 0)
        expected = 110 - 100 * exp(-0.05)
        self.assertAlmostEqual(black_scholes(deterministic, 'call'), expected)
        estimate = monte_carlo(deterministic, 'call', 100, 1)
        self.assertAlmostEqual(estimate.price, expected)
        self.assertEqual(estimate.standard_error, 0)

    def test_vanilla_monotonicities(self):
        higher_vol = Market(100, 100, 1, 0.05, 0.30)
        higher_strike = Market(100, 110, 1, 0.05, 0.20)
        for kind in ['call', 'put']:
            self.assertGreater(black_scholes(higher_vol, kind), black_scholes(self.market, kind))
        self.assertLess(black_scholes(higher_strike, 'call'), black_scholes(self.market, 'call'))

    def test_simulation_uses_independent_pairs_and_is_reproducible(self):
        small = monte_carlo(self.market, 'call', 1000, 2027)
        large = monte_carlo(self.market, 'call', 20000, 2027)
        self.assertEqual(small, monte_carlo(self.market, 'call', 1000, 2027))
        self.assertEqual(large.independent_pairs, 20000)
        self.assertLess(large.standard_error, small.standard_error)
        self.assertLess(abs(large.price - black_scholes(self.market, 'call')), 4 * large.standard_error)

    def test_infeasible_values_are_rejected(self):
        with self.assertRaises(ValueError):
            Market(100, 100, -1, 0.05, 0.20)
        with self.assertRaises(ValueError):
            monte_carlo(self.market, 'put', 1, 2027)


if __name__ == '__main__':
    unittest.main()
