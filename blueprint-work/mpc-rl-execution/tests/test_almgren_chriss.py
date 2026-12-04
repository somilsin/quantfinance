import numpy as np
import pytest

from exec_sim.baselines import almgren_chriss_inventory, mpc
from exec_sim.env import ExecutionSimulator


def test_zero_noise_mpc_recovers_linear_closed_form():
    simulator = ExecutionSimulator(horizon=10, quantity=1000, sigma_bps=0)
    observation, _ = simulator.reset(seed=51)
    inventory = [simulator.remaining]
    for _ in range(simulator.horizon):
        observation, _, _, _, _ = simulator.step(mpc(simulator, observation, volatility_prior=0))
        inventory.append(simulator.remaining)
    np.testing.assert_array_equal(inventory, np.arange(1000, -1, -100))


@pytest.mark.parametrize("risk", [1e-9, 0.25, 2.0])
def test_positive_risk_matches_independent_linear_system(risk):
    quantity, periods, impact = 1000, 16, 2.0
    middle = 2 + risk / impact
    recurrence = np.eye(periods - 1) * middle
    recurrence -= np.eye(periods - 1, k=1) + np.eye(periods - 1, k=-1)
    boundary = np.zeros(periods - 1)
    boundary[0] = quantity
    expected = np.r_[quantity, np.linalg.solve(recurrence, boundary), 0]
    result = almgren_chriss_inventory(quantity, periods, impact, risk)
    np.testing.assert_allclose(result, expected, rtol=1e-10)
    assert np.all(np.diff(result) <= 0)
