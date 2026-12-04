import unittest

import numpy as np

from study import LOOKBACK, make_features, portfolio_path, rank_weights, simulate_returns, walk_forward


class ResearchChecks(unittest.TestCase):
    def test_features_use_data_only_through_decision_close(self):
        returns = simulate_returns(seed=42, persistence=0.4, sessions=100)
        decision = 50
        window = returns[decision - LOOKBACK + 1 : decision + 1]
        expected = (window - window.mean(axis=1, keepdims=True)).mean(axis=0)
        np.testing.assert_allclose(make_features(returns)[decision], expected)

    def test_future_return_perturbation_preserves_first_fit_and_signal(self):
        returns = simulate_returns(seed=42, persistence=0.4, sessions=200)
        first_return = 80
        predictions, fits = walk_forward(returns, first_return, 190)
        decision = fits[0]["refit_close"]
        modified = returns.copy()
        modified[decision + 1 :, 0] += 0.1
        changed, changed_fits = walk_forward(modified, first_return, 190)
        self.assertEqual(fits[0], changed_fits[0])
        np.testing.assert_array_equal(predictions[0], changed[0])
        self.assertTrue(np.any(predictions[1:] != changed[1:]))
        for fit in fits:
            self.assertEqual(fit["latest_training_label_close"], fit["refit_close"])
            self.assertEqual(fit["first_fill_close"], fit["refit_close"] + 1)
            self.assertEqual(fit["first_realized_close"], fit["first_fill_close"] + 1)

    def test_portfolio_carries_drift_and_charges_full_traded_notional(self):
        returns = np.array([[0.1, 0.0], [0.0, 0.0]])
        targets = np.full_like(returns, 0.5)
        net, turnover = portfolio_path(returns, targets, fee_bps=10)
        expected_drift = 1.1 / 2.1 - 0.5
        np.testing.assert_allclose(turnover, [1.0, 2 * expected_drift])
        np.testing.assert_allclose(net, [0.999 * 1.05 - 1, -0.001 * 2 * expected_drift])

    def test_rank_weights_invest_only_in_highest_scores(self):
        scores = np.array([[0.0, 0.5, 0.2, 0.4, -0.1]])
        np.testing.assert_allclose(rank_weights(scores), [[0, 1 / 3, 1 / 3, 1 / 3, 0]])


if __name__ == "__main__":
    unittest.main()
