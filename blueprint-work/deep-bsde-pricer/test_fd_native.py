import unittest

try:
    import fd_native
except ModuleNotFoundError:
    fd_native = None

from numerics import analytical_call, basket_mc, crank_nicolson_call


@unittest.skipUnless(fd_native is not None, "Build fd_native and put it on PYTHONPATH")
class NativePricingTests(unittest.TestCase):
    def test_one_dimensional_reference_parity(self):
        for strike in (90.0, 100.0, 110.0):
            for barrier in (None, 105.0, 125.0):
                with self.subTest(strike=strike, barrier=barrier):
                    contract = dict(strike=strike, upper_barrier=barrier)
                    self.assertAlmostEqual(
                        fd_native.crank_nicolson_call(**contract), crank_nicolson_call(**contract), places=9,
                    )
        self.assertEqual(fd_native.crank_nicolson_call(upper_barrier=100), 0)

    def test_two_asset_grid_converges_toward_simulation(self):
        reference, error = basket_mc(2, pairs=700_000)
        coarse = fd_native.basket_call(nodes=61, steps=122)
        fine = fd_native.basket_call(nodes=201, steps=402)
        self.assertLess(abs(fine - reference), abs(coarse - reference))
        self.assertLess(abs(fine - reference), 3 * error)

    def test_perfect_correlation_reduces_to_one_asset(self):
        value = fd_native.basket_call(correlation=1, nodes=201, steps=402)
        self.assertAlmostEqual(value, analytical_call(), delta=0.006)

    def test_basket_symmetry_and_invalid_correlation(self):
        value = fd_native.basket_call(94, 107, vol_x=0.23, vol_y=0.18)
        swapped = fd_native.basket_call(107, 94, vol_x=0.18, vol_y=0.23)
        self.assertAlmostEqual(value, swapped, delta=0.005)
        with self.assertRaises(ValueError):
            fd_native.basket_call(correlation=1.01)
