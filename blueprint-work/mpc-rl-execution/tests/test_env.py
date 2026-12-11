import numpy as np
import pytest

from exec_sim.env import ExecutionEnv, ExecutionSimulator
from exec_sim.market_impact import BPS, ImpactModel, generate_market, sweep_offset_bps


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("passive", [False, True])
def test_exact_inventory_fee_and_shortfall(side, passive):
    simulator = ExecutionSimulator(horizon=9, quantity=711, side=side)
    simulator.reset(seed=7)
    rewards = []
    remaining = simulator.quantity
    for _ in range(simulator.horizon):
        _, reward, terminated, truncated, summary = simulator.step({"fraction": 0.11, "passive": passive})
        rewards.append(reward)
        remaining -= sum(fill.quantity for fill in summary["fills"])
        assert summary["remaining"] == remaining
        assert not truncated
    assert terminated and remaining == 0
    assert sum(fill.quantity for fill in simulator.fills) == simulator.quantity
    for fill in simulator.fills:
        rate = simulator.impact.maker_bps if fill.passive else simulator.impact.taker_bps
        assert fill.fee == pytest.approx(fill.quantity * fill.price * rate / BPS)
    pnl = sum(side * fill.quantity * (fill.price - simulator.arrival) + fill.fee for fill in simulator.fills)
    assert summary["shortfall_bps"] == pytest.approx(BPS * pnl / (simulator.quantity * simulator.arrival))
    assert sum(rewards) == pytest.approx(-summary["shortfall_bps"])
    assert summary["fill_rate"] == 1
    assert summary["pre_sweep_fill_rate"] < 1
    assert simulator.fills[-1].forced
    with pytest.raises(RuntimeError):
        simulator.step({"fraction": 0.0, "passive": 0})


def test_terminal_sweep_is_penalized_at_terminal_price():
    results = []
    for penalty in [0.0, 19.25]:
        simulator = ExecutionSimulator(horizon=1, impact=ImpactModel(sweep_penalty_bps=penalty, taker_bps=0))
        simulator.reset(seed=29)
        _, _, terminated, _, info = simulator.step({"fraction": 0, "passive": 0})
        fill, = info["fills"]
        assert terminated and fill.step == 1 and fill.quantity == simulator.quantity and fill.forced
        results.append(info["shortfall_bps"])
    assert results[1] - results[0] == pytest.approx(19.25)


def test_market_walks_ladder_and_power_law_impact():
    depth = np.array([100, 100, 100])
    assert sweep_offset_bps(50, depth, 1.0) == pytest.approx(1.0)
    assert sweep_offset_bps(200, depth, 1.0) == pytest.approx(1.4)
    assert sweep_offset_bps(350, depth, 1.0) > sweep_offset_bps(300, depth, 1.0)
    assert ImpactModel(temporary_bps=16, volume_exponent=0.5).temporary(25, 100) == 8


def test_gymnasium_contract():
    pytest.importorskip("gymnasium")
    from gymnasium.utils.env_checker import check_env

    env = ExecutionEnv(horizon=3, quantity=101)
    check_env(env, skip_render_check=True)
    first = env.reset(seed=42)[0]
    second = env.reset(seed=42)[0]
    assert np.array_equal(first, second)
    assert env.observation_space.contains(first)
    assert env.action_space.contains({"fraction": np.array([0.1], dtype=np.float32), "passive": 1})


def test_injected_episode_uses_its_open_prices_and_resets_to_default_path():
    from dataclasses import replace

    simulator = ExecutionSimulator(horizon=2, quantity=10, impact=ImpactModel(taker_bps=0))
    custom = replace(generate_market(2, 2, 0), mid=np.array([210.0, 220.0, 240.0]))
    simulator.reset(options={"market_path": custom, "volume_profile": [100.0, 200.0]})
    assert simulator.arrival == 210.0
    assert simulator.volume_profile.tolist() == [100.0, 200.0]
    simulator.step({"fraction": 0, "passive": 0})
    _, _, done, _, result = simulator.step({"fraction": 0, "passive": 0})
    assert done and result["remaining"] == 0 and result["fills"][0].price >= 240.0
    with pytest.raises(ValueError, match="aligned"):
        simulator.reset(options={"market_path": replace(custom, mid=custom.mid[:-1])})
    assert simulator.path is custom
    assert simulator.volume_profile.tolist() == [100.0, 200.0]
    simulator.reset(seed=2)
    assert simulator.arrival == 100.0
    assert simulator.volume_profile.tolist() != [100.0, 200.0]
