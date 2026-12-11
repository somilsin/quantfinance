"""Capture public venue inputs locally. Never add raw responses to the repository."""

import argparse
from datetime import date, UTC, datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import Request, urlopen


COINBASE = "https://api.exchange.coinbase.com"
DERIBIT = "https://www.deribit.com/api/v2"
ASSETS = ("BTC-USD", "ETH-USD", "SOL-USD", "ADA-USD", "LTC-USD", "LINK-USD")


def public_json(base, path, **params):
    url = base + path + ("?" + urlencode(params) if params else "")
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "quantfinance-validation/1"})
    with urlopen(request, timeout=35) as response:
        content = response.read()
    return json.loads(content), {"url": url, "response_sha256": sha256(content).hexdigest()}


def timestamp(day):
    return datetime.combine(day, datetime.min.time(), tzinfo=UTC)


def candles(product, start, end, seconds):
    by_time = {}
    sources = []
    cursor = start
    while cursor < end:
        stop = min(end, cursor + timedelta(seconds=250 * seconds))
        data, source = public_json(
            COINBASE, f"/products/{product}/candles", granularity=seconds,
            start=cursor.isoformat(), end=stop.isoformat(),
        )
        sources.append(source)
        for row in data:
            moment = int(row[0])
            if int(cursor.timestamp()) <= moment < int(stop.timestamp()):
                if len(row) != 6 or moment % seconds or row[1] > min(row[3:5]) or row[2] < max(row[3:5]):
                    raise ValueError(f"Unexpected Coinbase candle at {product} {moment}")
                if moment in by_time and by_time[moment] != row:
                    raise ValueError(f"Conflicting candles at {product} {moment}")
                by_time[moment] = row
        cursor = stop
        sleep(0.15)
    return {"seconds": seconds, "candles": [by_time[key] for key in sorted(by_time)], "sources": sources}


def save(output, name, payload):
    path = output / f"{name}.json"
    content = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(content)
    print(f"{name}: {sha256(content).hexdigest()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.snapshot_only:
        daily = {
            symbol: candles(symbol, timestamp(date(2024, 1, 1)), timestamp(date(2026, 1, 1)), 86_400)
            for symbol in ASSETS
        }
        save(args.output, "daily", daily)
        minute = candles("BTC-USD", timestamp(date(2025, 1, 6)), timestamp(date(2025, 1, 8)), 60)
        save(args.output, "minute", minute)
    book, source = public_json(COINBASE, "/products/BTC-USD/book", level=3)
    save(args.output, "orderbook", {"captured_utc": datetime.now(UTC).isoformat(), "source": source, "data": book})
    options, source = public_json(DERIBIT, "/public/get_book_summary_by_currency", currency="BTC", kind="option")
    save(args.output, "options", {"captured_utc": datetime.now(UTC).isoformat(), "source": source, "data": options})


if __name__ == "__main__":
    main()
