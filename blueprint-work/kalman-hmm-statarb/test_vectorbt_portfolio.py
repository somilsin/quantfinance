import importlib.util
import unittest

import numpy as np

from statarb import Result, measure, prices, signal_path
from vectorbt_portfolio import replay


@unittest.skipUnless(importlib.util.find_spec("vectorbt"), "Install requirements-vectorbt.txt")
class VectorBTPortfolioTests(unittest.TestCase):
    def test_zero_cost_accounting_matches_numpy(self):
        x, y, *_ = prices(length=350)
        model = signal_path(x, y)
        vector = replay(x, y, model, fee_bps=0, borrow_rate=0)
        numpy_return = measure(x, y, model, commission_bps=0, half_spread_bps=0, borrow_rate=0)["net_return"]
        self.assertAlmostEqual(np.prod(1 + vector.returns) - 1, numpy_return, places=10)

    def test_one_session_delay_and_final_liquidation(self):
        x = np.array([100, 100, 100, 100], dtype=float)
        y = np.array([100, 200, 220, 220], dtype=float)
        model = Result(np.ones(4), np.zeros(4), np.zeros(4), np.array([1, 0, 0, 0]))
        ledger = replay(x, y, model, warmup=0, fee_bps=0, borrow_rate=0)
        np.testing.assert_allclose(ledger.returns, [0.05, 0.0], atol=1e-12)
        self.assertGreater(ledger.traded_notional[1], 0)

    def test_both_legs_pay_fees_and_short_leg_pays_borrow(self):
        price = np.full(3, 100.0)
        model = Result(np.ones(3), np.zeros(3), np.zeros(3), np.ones(3))
        ledger = replay(price, price, model, warmup=0, fee_bps=10, borrow_rate=0.365, periods_per_year=365)
        np.testing.assert_allclose(ledger.traded_notional, [1, 1], atol=1e-12)
        np.testing.assert_allclose(ledger.commissions, [0.001, 0.001], atol=1e-12)
        np.testing.assert_allclose(ledger.borrow, [0.0005], atol=1e-12)
        np.testing.assert_allclose(ledger.returns, [-0.0025], atol=1e-12)
