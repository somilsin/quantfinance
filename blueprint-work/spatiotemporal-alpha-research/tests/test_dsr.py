import numpy as np
import pytest

from research.validation import (
    daily_metrics, deflated_sharpe, expected_max_sharpe, paired_block_test, sharpe_probability,
)


def test_bailey_lopez_de_prado_numerical_example():
    # See equations 1-2 and the numerical example in the authors' July 2014 preprint.
    benchmark = expected_max_sharpe(100, 0.5 / 250)
    assert benchmark == pytest.approx(0.1132, abs=0.00006)
    dsr, upper_tail = sharpe_probability(2.5 / np.sqrt(250), benchmark, 1250, -3, 10)
    assert dsr == pytest.approx(0.9004, abs=0.001)
    assert dsr + upper_tail == pytest.approx(1)


def test_trial_correction_deflates_sharpe_and_handles_single_trial():
    rng = np.random.default_rng(22)
    returns = rng.normal(0.002, 0.02, 300)
    assert expected_max_sharpe(1, 0.02) == 0
    single, single_tail = deflated_sharpe(returns, 1, 0.02)
    multiple, multiple_tail = deflated_sharpe(returns, 12, 0.02)
    assert 0 <= multiple < single <= 1
    assert 0 <= single_tail < multiple_tail <= 1
    assert np.isnan(deflated_sharpe(np.ones(20), 4, 0.02)[0])


def test_daily_metrics_and_paired_block_test():
    scores = np.tile(np.arange(10, dtype=float), (30, 1))
    outcomes = scores * 0.001
    ic, rank_ic, spread = daily_metrics(scores, outcomes)
    np.testing.assert_allclose(ic, 1)
    np.testing.assert_allclose(rank_ic, 1)
    np.testing.assert_allclose(spread, 0.008)
    effect, low, high, p_value = paired_block_test(rank_ic, np.zeros(30), 10, 200, 123)
    np.testing.assert_allclose([effect, low, high], 1)
    assert p_value == pytest.approx(1 / 201)
