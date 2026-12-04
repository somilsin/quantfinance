"""Native NautilusTrader L2 replay and fill accounting for simulated venues."""

from decimal import Decimal

import numpy as np
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.book import OrderBook
from nautilus_trader.model.data import BookOrder, OrderBookDelta, OrderBookDeltas
from nautilus_trader.model.enums import AccountType, BookAction, BookType, OmsType, OrderSide, RecordFlag, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Currency, Money, Price, Quantity
from nautilus_trader.trading.strategy import Strategy

from .baselines import twap
from .market_impact import BPS, ImpactModel, expected_volume, generate_market


class ExecutionReplayStrategy(Strategy):
    """Run a policy against native simulated fills on an L2 snapshot/delta stream."""

    def __init__(self, instrument_id, quantity, horizon, policy, side=1):
        super().__init__()
        if quantity < 1 or horizon < 1 or side not in {-1, 1}:
            raise ValueError("invalid parent order")
        self.instrument_id = instrument_id
        self.quantity = quantity
        self.remaining = quantity
        self.horizon = horizon
        self.policy = policy
        self.side = side
        self.volume_profile = expected_volume(horizon)
        self.impact = ImpactModel()
        self.step_index = 0
        self.book = OrderBook(instrument_id, BookType.L2_MBP)
        self.arrival = None
        self.history = []
        self.fills = []
        self.decisions = {}

    def on_start(self):
        self.instrument = self.cache.instrument(self.instrument_id)
        if self.instrument is None:
            raise RuntimeError(f"missing instrument {self.instrument_id}")
        self.subscribe_order_book_deltas(self.instrument_id, BookType.L2_MBP, managed=False)

    def on_order_book_deltas(self, deltas):
        self.book.apply_deltas(deltas)
        bid, ask = self.book.best_bid_price(), self.book.best_ask_price()
        if bid is None or ask is None or self.step_index > self.horizon or not self.remaining:
            return
        mid = (float(bid) + float(ask)) / 2
        if self.arrival is None:
            self.arrival = mid
        self.history.append(mid)
        self.cancel_all_orders(self.instrument_id)
        forced = self.step_index == self.horizon
        if forced:
            quantity, passive = self.remaining, False
        else:
            bids = sum(level.size() for level in self.book.bids())
            asks = sum(level.size() for level in self.book.asks())
            returns = BPS * np.diff(np.log(self.history[-9:]))
            volatility = float(returns.std(ddof=1)) if len(returns) >= 2 else 0.0
            last_slippage = max(0.0, self.fills[-1]["slippage_bps"]) if self.fills else 0.0
            observation = np.array([
                self.remaining / self.quantity, (self.horizon - self.step_index) / self.horizon,
                BPS * (float(ask) - float(bid)) / mid, self.side * (bids - asks) / (bids + asks),
                volatility, last_slippage,
            ], dtype=np.float32)
            action = self.policy(self, observation)
            quantity = int(round(np.clip(action["fraction"], 0, 1) * self.remaining))
            passive = bool(action["passive"])
        if quantity:
            order_side = OrderSide.BUY if self.side == 1 else OrderSide.SELL
            args = (self.instrument_id, order_side, self.instrument.make_qty(quantity))
            if passive:
                order = self.order_factory.limit(
                    *args, price=bid if self.side == 1 else ask, post_only=True,
                )
            else:
                order = self.order_factory.market(*args, time_in_force=TimeInForce.IOC)
            self.decisions[order.client_order_id] = (mid, forced)
            self.submit_order(order)
        self.step_index += 1

    def on_order_filled(self, event):
        quantity = int(event.last_qty.as_double())
        price = event.last_px.as_double()
        fee = event.commission.as_double()
        decision_mid, forced = self.decisions[event.client_order_id]
        shortfall = self.side * quantity * (price - self.arrival) + fee
        self.remaining -= quantity
        self.fills.append({
            "timestamp_ns": event.ts_event,
            "quantity": quantity,
            "fill_price": price,
            "liquidity": event.liquidity_side.name,
            "fee": fee,
            "fee_currency": event.commission.currency.code,
            "slippage_bps": BPS * self.side * (price - decision_mid) / decision_mid,
            "implementation_shortfall_bps": BPS * shortfall / (self.quantity * self.arrival),
            "terminal_order": forced,
        })


def synthetic_deltas(instrument, horizon, sigma, seed, terminal_quantity):
    path = generate_market(seed, horizon, sigma)
    instrument_id = instrument.id
    snapshots = []
    for step, mid in enumerate(path.mid):
        index = min(step, horizon - 1)
        timestamp = 1_700_000_000_000_000_000 + step * 1_000_000_000
        sequence = step + 1
        deltas = [OrderBookDelta.clear(instrument_id, sequence, timestamp, timestamp)]
        for side, depths, sign, start_id in (
            (OrderSide.BUY, path.bid_depth[index], -1, 1),
            (OrderSide.SELL, path.ask_depth[index], 1, 11),
        ):
            for level, depth in enumerate(depths):
                sign_offset = sign * (path.half_spread_bps[index] + 0.8 * level) / BPS
                price = instrument.make_price(mid * (1 + sign_offset))
                size = int(depth) + (terminal_quantity if step == horizon and level == 4 else 0)
                order = BookOrder(side, price, instrument.make_qty(size), start_id + level)
                flags = int(RecordFlag.F_SNAPSHOT)
                if sign > 0 and level == len(depths) - 1:
                    flags |= int(RecordFlag.F_LAST)
                deltas.append(OrderBookDelta(instrument_id, BookAction.ADD, order, flags, sequence, timestamp, timestamp))
        snapshots.append(OrderBookDeltas(instrument_id, deltas))
    return snapshots


def run_synthetic_replay(policy=twap, *, seed=2026, horizon=20, quantity=1000, sigma=6.0, side=1):
    venue = Venue("SIM")
    symbol = Symbol("ETH/USD")
    usd, eth = Currency.from_str("USD"), Currency.from_str("ETH")
    instrument = CurrencyPair(
        instrument_id=InstrumentId(symbol, venue), raw_symbol=symbol, base_currency=eth, quote_currency=usd,
        price_precision=4, size_precision=0, price_increment=Price.from_str("0.0001"),
        size_increment=Quantity.from_int(1), ts_event=0, ts_init=0,
        maker_fee=Decimal("-0.00002"), taker_fee=Decimal("0.0001"),
    )
    strategy = ExecutionReplayStrategy(instrument.id, quantity, horizon, policy, side)
    engine = BacktestEngine(BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    try:
        engine.add_venue(
            venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.CASH,
            starting_balances=[Money(1000 * quantity, usd), Money(quantity, eth)],
            book_type=BookType.L2_MBP, liquidity_consumption=True,
        )
        engine.add_instrument(instrument)
        engine.add_data(synthetic_deltas(instrument, horizon, sigma, seed, quantity))
        engine.add_strategy(strategy)
        engine.run()
        fill_rate = (quantity - strategy.remaining) / quantity
        return {
            "fill_rate": fill_rate,
            "shortfall_bps": sum(fill["implementation_shortfall_bps"] for fill in strategy.fills),
            "fills": strategy.fills,
        }
    finally:
        engine.dispose()
