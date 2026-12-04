"""Generate a reproducible local event fixture for the deterministic L2 replay."""

import argparse
import csv
import random
from pathlib import Path
from typing import Iterator, NamedTuple

SCALE = 100_000_000


class Event(NamedTuple):
    timestamp: int
    order_id: int
    price: int
    quantity: int
    side: str
    action: str


def generate_events(count: int, seed: int = 42) -> Iterator[Event]:
    rng = random.Random(seed)
    scheduled: dict[int, str] = {}
    next_id = 1
    for sequence in range(count):
        timestamp = sequence * 100
        roll = rng.random()
        if not scheduled or (len(scheduled) < 64 and roll < 0.38):
            side = rng.choice(("BID", "ASK"))
            order_id = next_id
            next_id += 1
            scheduled[order_id] = side
            action = "ADD"
        elif roll < 0.63:
            # A prior trade can have fully filled this order. Replay tests that rejection.
            order_id = rng.choice(tuple(scheduled))
            side = scheduled[order_id]
            action = "MODIFY"
        elif roll < 0.85:
            order_id = rng.choice(tuple(scheduled))
            yield Event(timestamp, order_id, 0, 0, scheduled.pop(order_id), "CANCEL")
            continue
        else:
            side = rng.choice(("BID", "ASK"))
            yield Event(timestamp, 0, 0, rng.randrange(1, 24) * SCALE, side, "TRADE")
            continue
        offset = rng.randrange(1, 9) * SCALE
        price = 100 * SCALE + (-offset if side == "BID" else offset)
        yield Event(timestamp, order_id, price, rng.randrange(1, 16) * SCALE, side, action)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be nonnegative")
    with args.output.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(Event._fields)
        writer.writerows(generate_events(args.count, args.seed))


if __name__ == "__main__":
    main()
