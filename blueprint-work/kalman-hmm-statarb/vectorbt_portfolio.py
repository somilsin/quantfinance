"""VectorBT replay of one-session-delayed, shared-cash pairs orders."""

from dataclasses import dataclass

import numpy as np

from statarb import performance, target_weights


@dataclass(frozen=True)
class Ledger:
    returns: np.ndarray
    traded_notional: np.ndarray
    commissions: np.ndarray
    borrow: np.ndarray
    turnover: np.ndarray


def replay(x, y, model, warmup=250, fee_bps=5, borrow_rate=0.03, periods_per_year=252):
    import pandas as pd
    import vectorbt as vbt

    if not np.isfinite([fee_bps, borrow_rate, periods_per_year]).all() or min(fee_bps, borrow_rate) < 0 or periods_per_year <= 0:
        raise ValueError("Use finite nonnegative cost inputs and positive periods per year.")
    executed_prices = pd.DataFrame(np.column_stack((x, y))[warmup + 1:], columns=["x", "y"])
    weights = target_weights(x, y, model, warmup)
    if not np.isfinite(weights).all():
        raise ValueError("Trade targets must be finite.")
    targets = np.vstack((weights, [0.0, 0.0]))
    portfolio = vbt.Portfolio.from_orders(
        executed_prices, size=targets, size_type="targetpercent", direction="both",
        price=executed_prices, val_price=executed_prices, init_cash=1.0, cash_sharing=True,
        group_by=True, call_seq="auto", update_value=False, fees=fee_bps / 10_000,
        min_size=0.0, allow_partial=False, raise_reject=True,
    )
    equity = portfolio.value().to_numpy().reshape(-1)
    assets = portfolio.assets().to_numpy()
    if not np.allclose(assets[-1], 0, atol=1e-12) or np.any(equity <= 0):
        raise ValueError("The replay must liquidate at positive equity.")
    short_value = -np.minimum(assets[:-1], 0) * executed_prices.to_numpy()[:-1]
    borrowed = short_value.sum(axis=1) * borrow_rate / periods_per_year
    # Borrow is a separate daily drag. VectorBT's target sizing sees its own fee-adjusted equity.
    starting_equity = np.r_[1, equity[1:-1]]
    returns = (equity[1:] - starting_equity - borrowed) / starting_equity
    orders = portfolio.orders.records
    trades = np.bincount(orders.idx, weights=orders["size"] * orders.price, minlength=len(equity))
    fees = np.bincount(orders.idx, weights=orders.fees, minlength=len(equity))
    # Mark existing positions at the current fill price before dividing trade notional.
    previous_assets = np.vstack(([0.0, 0.0], assets[:-1]))
    cash_before = np.r_[1, portfolio.cash().to_numpy().reshape(-1)[:-1]]
    pre_trade_equity = cash_before + (previous_assets * executed_prices.to_numpy()).sum(axis=1)
    turn = trades / pre_trade_equity
    # Put entry and first rebalance on the first reported holding interval.
    turnover = turn[1:].copy()
    turnover[0] += turn[0]
    return Ledger(returns, trades, fees, borrowed, turnover)


def measure_vectorbt(x, y, model, warmup=250, fee_bps=5, borrow_rate=0.03, periods_per_year=252):
    ledger = replay(x, y, model, warmup, fee_bps, borrow_rate, periods_per_year)
    return performance(ledger.returns, ledger.turnover, periods_per_year) | {
        "commission_total_initial_equity": float(ledger.commissions.sum()),
        "borrow_total_initial_equity": float(ledger.borrow.sum()),
    }
