"""A deliberately naive Python oracle and exact fixed-point replay comparisons."""

from dataclasses import dataclass
from math import isclose

from scripts.generate_synthetic_l2 import SCALE, Event, generate_events


@dataclass
class Resting:
    side: str
    price: int
    quantity: int


class ReferenceBook:
    def __init__(self, capacity: int = 128):
        self.orders: dict[int, Resting] = {}
        self.last_timestamp: int | None = None
        self.capacity = capacity

    def levels(self, side: str) -> list[tuple[int, int]]:
        quantities: dict[int, int] = {}
        for order in self.orders.values():
            if order.side == side:
                quantities[order.price] = quantities.get(order.price, 0) + order.quantity
        return sorted(quantities.items(), reverse=side == "BID")

    def crosses(self, side: str, price: int) -> bool:
        other = self.levels("ASK" if side == "BID" else "BID")
        return bool(other and (price >= other[0][0] if side == "BID" else price <= other[0][0]))

    def update(self, event: Event) -> tuple[str, int]:
        if self.last_timestamp is not None and event.timestamp < self.last_timestamp:
            return "OUT_OF_ORDER", 0
        self.last_timestamp = event.timestamp
        order = self.orders.get(event.order_id)
        if event.action == "ADD":
            if event.order_id <= 0 or event.price <= 0 or event.quantity <= 0:
                return "INVALID_VALUE", 0
            if order:
                return "DUPLICATE_ORDER", 0
            if self.crosses(event.side, event.price):
                return "CROSSED_BOOK", 0
            if len(self.orders) >= self.capacity:
                return "CAPACITY", 0
            self.orders[event.order_id] = Resting(event.side, event.price, event.quantity)
        elif event.action == "MODIFY":
            if not order:
                return "UNKNOWN_ORDER", 0
            if event.price <= 0 or event.quantity <= 0:
                return "INVALID_VALUE", 0
            if self.crosses(order.side, event.price):
                return "CROSSED_BOOK", 0
            if event.price != order.price or event.quantity > order.quantity:
                del self.orders[event.order_id]
                self.orders[event.order_id] = Resting(order.side, event.price, event.quantity)
            else:
                order.quantity = event.quantity
        elif event.action == "CANCEL":
            if not order:
                return "UNKNOWN_ORDER", 0
            del self.orders[event.order_id]
        else:
            return self.trade(event)
        return "ACCEPTED", 0

    def trade(self, event: Event) -> tuple[str, int]:
        if event.quantity <= 0 or event.price < 0:
            return "INVALID_VALUE", 0
        # Python's stable sort uses insertion order to break ties within a price level.
        buys = event.side == "BID"
        resting = "ASK" if buys else "BID"
        selected = [(order_id, order) for order_id, order in self.orders.items() if order.side == resting]
        selected.sort(key=lambda pair: pair[1].price if buys else -pair[1].price)
        remaining = event.quantity
        for order_id, order in selected:
            beyond_limit = order.price > event.price if buys else order.price < event.price
            if remaining == 0 or (event.price and beyond_limit):
                break
            executed = min(remaining, order.quantity)
            remaining -= executed
            order.quantity -= executed
            if order.quantity == 0:
                del self.orders[order_id]
        return "ACCEPTED", event.quantity - remaining

    def snapshot(self, depth):
        bids = self.levels("BID")
        asks = self.levels("ASK")
        bid = bids[0] if bids else None
        ask = asks[0] if asks else None
        bid_volume = sum(quantity for _, quantity in bids[:depth])
        ask_volume = sum(quantity for _, quantity in asks[:depth])
        total = bid_volume + ask_volume
        imbalance = (bid_volume - ask_volume) / total if total else 0.0
        if not bid or not ask:
            return bid, ask, None, None, imbalance
        mid = (bid[0] + ask[0]) / (2 * SCALE)
        microprice = (bid[0] * ask[1] + ask[0] * bid[1]) / ((bid[1] + ask[1]) * SCALE)
        return bid, ask, mid, microprice, imbalance


def test_python_oracle_preserves_price_time_and_ignores_old_events():
    book = ReferenceBook()
    assert book.update(Event(1, 1, 99 * SCALE, 2 * SCALE, "BID", "ADD")) == ("ACCEPTED", 0)
    assert book.update(Event(1, 2, 101 * SCALE, SCALE, "ASK", "ADD")) == ("ACCEPTED", 0)
    assert book.update(Event(2, 3, 101 * SCALE, 3 * SCALE, "ASK", "ADD")) == ("ACCEPTED", 0)
    assert book.update(Event(3, 0, 101 * SCALE, SCALE, "BID", "TRADE")) == ("ACCEPTED", SCALE)
    assert book.update(Event(4, 2, 0, 0, "ASK", "CANCEL")) == ("UNKNOWN_ORDER", 0)
    assert book.update(Event(3, 1, 0, 0, "BID", "CANCEL")) == ("OUT_OF_ORDER", 0)
    bid, ask, mid, microprice, imbalance = book.snapshot(1)
    assert bid == (99 * SCALE, 2 * SCALE)
    assert ask == (101 * SCALE, 3 * SCALE)
    assert (mid, microprice, imbalance) == (100.0, 99.8, -0.2)


def test_fixture_is_deterministic_and_contains_all_update_types():
    first = list(generate_events(1_000, seed=42))
    assert first == list(generate_events(1_000, seed=42))
    assert first != list(generate_events(1_000, seed=43))
    assert {event.action for event in first} == {"ADD", "MODIFY", "CANCEL", "TRADE"}
    assert all(event.timestamp == index * 100 for index, event in enumerate(first))


def test_cpp_exact_bbo_and_imbalance_parity_on_100k_events():
    import lob_py

    events = list(generate_events(100_000, seed=42))
    native_events = [
        lob_py.Event(event.timestamp, event.order_id, event.price, event.quantity,
                     getattr(lob_py.Side, event.side), getattr(lob_py.Action, event.action))
        for event in events
    ]
    engine = lob_py.ReplayEngine(128)
    reference = ReferenceBook(128)
    depth = 5
    snapshots = engine.run(native_events, depth)
    assert len(snapshots) == len(events)
    for event, actual in zip(events, snapshots, strict=True):
        expected = reference.update(event)
        bid, ask, mid, microprice, imbalance = reference.snapshot(depth)
        assert actual.timestamp == event.timestamp
        assert (actual.status.name, actual.matched) == expected
        assert (None if actual.bid is None else (actual.bid.price, actual.bid.quantity)) == bid
        assert (None if actual.ask is None else (actual.ask.price, actual.ask.quantity)) == ask
        assert actual.imbalance == imbalance
        if mid is None:
            assert actual.mid_price is None and actual.microprice is None
        else:
            assert isclose(actual.mid_price, mid, rel_tol=1e-14)
            assert isclose(actual.microprice, microprice, rel_tol=1e-14)
