import numpy as np
import pytest

from research.features import build_panel, coinbase_panel, forward_returns, rolling_graph, trade_returns
from research.validation import walk_forward


@pytest.mark.parametrize(("horizon", "embargo"), [(1, 0), (1, 5), (5, 0), (5, 7)])
def test_all_training_labels_end_before_test_and_embargo(horizon, embargo):
    folds = list(walk_forward(first=21, stop=125, min_train=30, folds=4, horizon=horizon, embargo=embargo))
    assert len(folds[0].train) == 30
    for fold in folds:
        assert np.all(fold.train + horizon < fold.test[0] - embargo)
        assert fold.train[-1] + horizon == fold.test[0] - embargo - 1
        assert np.intersect1d(fold.train, fold.test).size == 0
    test_dates = np.concatenate([fold.test for fold in folds])
    np.testing.assert_array_equal(test_dates, np.arange(test_dates[0], 125))


def test_rejects_insufficient_samples():
    with pytest.raises(ValueError, match="Insufficient"):
        list(walk_forward(first=20, stop=40, min_train=20, folds=2, horizon=1, embargo=2))


def test_forward_returns_exclude_the_return_ending_at_the_decision():
    returns = np.array([[0.00], [0.03], [0.05], [-0.02], [0.10]])
    result = forward_returns(returns, 2)
    np.testing.assert_allclose(result[:3, 0], [1.03 * 1.05 - 1, 1.05 * 0.98 - 1, 0.98 * 1.10 - 1])
    assert np.isnan(result[-2:]).all()


def test_coinbase_labels_wait_one_full_closed_bar_before_the_fill(tmp_path):
    import json

    prices = [100, 110, 121, 125, 135, 145, 150, 162]
    rows = [[i * 86400, p - 1, p + 1, p, p, 50] for i, p in enumerate(prices)]
    path = tmp_path / "daily.json"
    path.write_text(json.dumps({symbol: {"seconds": 86400, "candles": rows} for symbol in "ABCDE"}))
    panel = coinbase_panel(path)
    assert panel.execution_delay == 2
    label = forward_returns(trade_returns(panel), 1)
    np.testing.assert_allclose(label[:-3, 0], np.asarray(prices[3:]) / prices[2:-1] - 1)
    assert np.isnan(label[-3:]).all()


def test_future_price_and_volume_mutations_do_not_modify_history():
    import pandas as pd

    rng = np.random.default_rng(9)
    dates = pd.bdate_range("2020-01-01", periods=65)
    assets = tuple("ABCDE")
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, (65, 5)), axis=0)
    volume = np.full_like(close, 1e5)
    initial = build_panel(dates, assets, close, close * 1.01, close * 0.99, close, volume, "test")
    close[43:] *= rng.uniform(0.8, 1.2, close[43:].shape)
    volume[43:] *= 10
    changed = build_panel(dates, assets, close, close * 1.01, close * 0.99, close, volume, "test")
    np.testing.assert_allclose(initial.features[:43], changed.features[:43], equal_nan=True)
    old_edges = rolling_graph(initial.returns, 24, 2)
    new_edges = rolling_graph(changed.returns, 24, 2)
    np.testing.assert_array_equal(old_edges[:43], new_edges[:43])
    assert np.any(old_edges[43:] != new_edges[43:])
    assert np.all(old_edges == old_edges.transpose(0, 2, 1))
    assert np.all(np.diagonal(old_edges, axis1=1, axis2=2))
