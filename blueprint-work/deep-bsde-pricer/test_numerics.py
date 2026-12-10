import unittest
from importlib.util import find_spec
from math import exp, sqrt

from numerics import analytical_call, basket_mc, crank_nicolson_call, heston_mc


class PricingTests(unittest.TestCase):
    def test_finite_difference_convergence(self):
        exact = analytical_call()
        coarse = abs(crank_nicolson_call(nodes=101, steps=70)-exact)
        fine = abs(crank_nicolson_call(nodes=401, steps=250)-exact)
        self.assertLess(fine, coarse)
        self.assertLess(fine/exact, 0.001)

    def test_knockout_is_bounded_by_vanilla(self):
        barrier = crank_nicolson_call(upper_barrier=125.)
        self.assertTrue(0. < barrier < analytical_call())
        self.assertEqual(crank_nicolson_call(upper_barrier=95.), 0.)

    def test_monte_carlo_matches_one_dimensional_analytic_price(self):
        mc, se = basket_mc(1)
        self.assertLess(abs(mc-analytical_call()), 4*se)

    @unittest.skipUnless(find_spec("QuantLib"), "Install QuantLib for the external pricing check")
    def test_vanilla_prices_match_quantlib(self):
        import QuantLib as ql

        spot, rate, volatility, expiry = 100.0, 0.04, 0.20, 1.0
        discount = exp(-rate * expiry)
        for strike in (90.0, 100.0, 110.0):
            with self.subTest(strike=strike):
                payoff = ql.PlainVanillaPayoff(ql.Option.Call, strike)
                reference = ql.BlackCalculator(
                    payoff, spot / discount, volatility * sqrt(expiry), discount
                ).value()
                exact = analytical_call(spot, strike, rate, volatility, expiry)
                finite_difference = crank_nicolson_call(spot, strike, rate, volatility, expiry)
                self.assertAlmostEqual(exact, reference, places=10)
                self.assertAlmostEqual(finite_difference, reference, delta=0.005)

    def test_heston_constant_variance_matches_analytic_price(self):
        value, se = heston_mc(pairs=4000, steps=35, initial_variance=0.04, mean_variance=0.04, vol_of_vol=0.)
        self.assertAlmostEqual(value, analytical_call(), places=9)
        self.assertAlmostEqual(se, 0., places=9)


if __name__ == '__main__':
    unittest.main()
