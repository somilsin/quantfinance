import pytest


def test_deterministic_native_replay_and_taker_fees():
    pytest.importorskip("nautilus_trader")
    from exec_sim.nautilus_strategy import run_synthetic_replay

    first = run_synthetic_replay(seed=56, horizon=4, quantity=120)
    second = run_synthetic_replay(seed=56, horizon=4, quantity=120)
    assert first == second
    assert first["fill_rate"] == 1
    assert sum(fill["quantity"] for fill in first["fills"]) == 120
    assert all(fill["fee_currency"] == "USD" and fill["liquidity"] == "TAKER" for fill in first["fills"])
    assert sum(fill["fee"] for fill in first["fills"]) > 0
    assert first["shortfall_bps"] == pytest.approx(
        sum(fill["implementation_shortfall_bps"] for fill in first["fills"])
    )
