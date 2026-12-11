"""Validate the portfolio against local, checksummed public market snapshots."""

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from hashlib import sha256
import json
from math import isclose, log
from pathlib import Path
import sys

import numpy as np


PROJECTS = Path(__file__).resolve().parents[1] / "blueprint-work"


def read(source, name):
    return json.loads((source / f"{name}.json").read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def daily_matrix(data):
    rows = np.asarray([item["candles"] for item in data.values()], dtype=float)
    times = rows[0, :, 0]
    if not np.all(rows[:, :, 0] == times) or not np.all(np.diff(times) == 86400):
        raise ValueError("Daily panel has a timestamp mismatch or a gap.")
    labels = [datetime.fromtimestamp(t, UTC).date().isoformat() for t in times]
    return labels, rows[:, :, 4].T


def validate_book(source):
    import lob_py

    captured = read(source, "orderbook")
    data = captured["data"]
    quantities = [defaultdict(int), defaultdict(int)]
    ids = set()
    events = []
    for side_index, (side, levels) in enumerate(((lob_py.Side.BID, data["bids"]), (lob_py.Side.ASK, data["asks"]))):
        for raw_price, raw_size, venue_id in levels:
            price, size = (Decimal(value) * 100_000_000 for value in (raw_price, raw_size))
            if price != int(price) or size != int(size) or venue_id in ids:
                raise ValueError("Snapshot confounded native fixed-point or order ID semantics.")
            quantities[side_index][int(price)] += int(size)
            ids.add(venue_id)
            events.append(lob_py.Event(0, len(events) + 1, int(price), int(size), side, lob_py.Action.ADD))
    native = lob_py.ReplayEngine(len(events)).run(events, 5)
    if any(snapshot.status != lob_py.Status.ACCEPTED for snapshot in native):
        raise ValueError("The native book rejected a venue snapshot order.")
    bids, asks = quantities
    best_bid, best_ask = max(bids), min(asks)
    bid5 = sum(bids[price] for price in sorted(bids, reverse=True)[:5])
    ask5 = sum(asks[price] for price in sorted(asks)[:5])
    final = native[-1]
    expected = ((best_bid, bids[best_bid]), (best_ask, asks[best_ask]))
    actual = ((final.bid.price, final.bid.quantity), (final.ask.price, final.ask.quantity))
    if actual != expected or not isclose(final.imbalance, (bid5 - ask5) / (bid5 + ask5), abs_tol=1e-12):
        raise AssertionError("Best quotes, touch quantity or five-level imbalance differ from the venue snapshot.")
    return {
        "source_sha256": digest(source / "orderbook.json"), "captured_utc": captured["captured_utc"],
        "sequence": data["sequence"], "accepted_orders": len(events),
        "bid_levels": len(bids), "ask_levels": len(asks), "best_quotes_and_depth_match": True,
    }


def validate_pricing(source):
    import fd_native

    sys.path.insert(0, str(PROJECTS / "deep-bsde-pricer"))
    from numerics import analytical_call, basket_mc

    captured = read(source, "options")
    by_expiry = defaultdict(list)
    for row in captured["data"]["result"]:
        _, expiry, strike, kind = row["instrument_name"].split("-")
        if kind != "C" or not row.get("bid_price") or not row.get("ask_price") or not row.get("mark_iv"):
            continue
        if row["bid_price"] > row["ask_price"] or not row.get("underlying_price"):
            continue
        strike = float(strike)
        finish = datetime.strptime(expiry, "%d%b%y").replace(tzinfo=UTC, hour=8)
        observed = datetime.fromtimestamp(row["creation_timestamp"] / 1000, UTC)
        years = (finish - observed).total_seconds() / (365 * 86_400)
        if 7 <= years * 365 <= 100 and abs(log(strike / row["underlying_price"])) <= 0.18:
            by_expiry[finish].append((strike, years, row))
    candidates = [rows for rows in by_expiry.values() if len(rows) >= 6]
    strikes = min(candidates, key=lambda rows: abs(rows[0][1] * 365 - 30))
    strikes.sort(key=lambda contract: (abs(log(contract[0] / contract[2]["underlying_price"])), contract[0]))
    anchor = strikes[0][2]
    held_out = [item for item in strikes[1:] if abs(log(item[0] / item[2]["underlying_price"])) >= 0.02][:8]
    if not held_out:
        raise ValueError("No eligible holdout strikes.")
    diagnostics = []
    for strike, years, quote in held_out:
        forward = quote["underlying_price"]
        vol = anchor["mark_iv"] / 100
        args = dict(spot=forward, strike=strike, rate=0.0, vol=vol, expiry=years)
        native = fd_native.crank_nicolson_call(**args, nodes=1001, steps=800) / forward
        analytical = analytical_call(**args) / forward
        if abs(native - analytical) >= 0.00005:
            raise AssertionError("Native solver exceeds its independent analytical tolerance.")
        bid, ask = quote["bid_price"], quote["ask_price"]
        diagnostics.append({
            "instrument": quote["instrument_name"], "native_vs_closed_form_btc": abs(native - analytical),
            "flat_iv_mid_abs_error_btc": abs(native - (bid + ask) / 2),
            "flat_iv_inside_bid_ask": bid <= native <= ask,
        })
    daily = read(source, "daily")
    _, closes = daily_matrix(daily)
    selection = [list(daily).index(symbol) for symbol in ("BTC-USD", "ETH-USD")]
    log_returns = np.diff(np.log(closes[-91:, selection]), axis=0)
    vol_x, vol_y = log_returns.std(axis=0, ddof=1) * np.sqrt(365)
    correlation = np.corrcoef(log_returns.T)[0, 1]
    expiry = 1 / 12
    basket = fd_native.basket_call(
        rate=0, vol_x=vol_x, vol_y=vol_y, correlation=correlation, expiry=expiry, nodes=201, steps=402,
    )
    mc, error = basket_mc(2, pairs=700_000, rate=0, vol=(vol_x, vol_y), expiry=expiry, correlation=correlation)
    if abs(basket - mc) >= max(3 * error, 0.01):
        raise AssertionError("Market-calibrated basket exceeds its Monte Carlo tolerance.")
    return {
        "option_source_sha256": digest(source / "options.json"), "captured_utc": captured["captured_utc"],
        "volatility_anchor": anchor["instrument_name"], "holdout_calls": diagnostics,
        "unquoted_basket": {
            "training_daily_candles_sha256": digest(source / "daily.json"), "annual_vols": [vol_x, vol_y],
            "correlation": correlation, "native": basket, "antithetic_mc": mc, "mc_standard_error": error,
        },
    }


def validate_pairs(source):
    sys.path.insert(0, str(PROJECTS / "kalman-hmm-statarb"))
    from screener import screen
    from statarb import signal_path
    from vectorbt_portfolio import measure_vectorbt

    daily = read(source, "daily")
    dates, closes = daily_matrix(daily)
    train = dates.index("2025-01-01")
    normalized = 100 * closes / closes[0]
    names = list(daily)
    selected = [row | {"x": names[row["x"]], "y": names[row["y"]]} for row in screen(normalized, train)]
    book = {}
    for pair in dict.fromkeys([("BTC-USD", "ETH-USD"), *((row["x"], row["y"]) for row in selected)]):
        x, y = (normalized[:, names.index(symbol)] for symbol in pair)
        models = {
            "rolling_ols": signal_path(x, y, warmup=train, use_gate=False, dynamic=False),
            "kalman": signal_path(x, y, warmup=train, use_gate=False),
            "kalman_hmm": signal_path(x, y, warmup=train),
        }
        book[" / ".join(pair)] = {
            label: {str(fee): measure_vectorbt(x, y, model, train, fee, 0.03, 365) for fee in (10, 25, 50)}
            for label, model in models.items()
        }
    return {
        "source_sha256": digest(source / "daily.json"), "training_bucket_end": dates[train - 1],
        "first_decision_bucket": dates[train], "first_fill_bucket": dates[train + 1],
        "last_liquidation_bucket": dates[-1], "holm_passed_pairs": selected, "illustrative_replays": book,
    }


def validate_execution(source, checkpoint):
    sys.path.insert(0, str(PROJECTS / "mpc-rl-execution" / "src"))
    from exec_sim.baselines import mpc, twap, vwap
    from exec_sim.env import ExecutionSimulator
    from exec_sim.evaluation import metrics
    from exec_sim.market_impact import generate_market

    policies = {"TWAP": twap, "VWAP": vwap, "AC-MPC": mpc}
    horizon, quantity = 20, 1000
    if checkpoint:
        import torch
        from exec_sim.ppo_cvar_agent import ActorCritic

        torch.set_num_threads(1)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        horizon, quantity = (saved["metadata"][key] for key in ("horizon", "quantity"))
        model = ActorCritic(horizon)
        model.load_state_dict(saved["state_dict"])
        model.eval()
        policies["PPO-CVaR"] = model.policy
    bars = np.asarray(read(source, "minute")["candles"], dtype=float)
    if len(bars) != 2880 or not np.all(np.diff(bars[:, 0]) == 60):
        raise ValueError("Expected two complete and consecutive UTC days of one-minute candles.")
    opening, volume = bars[:, 3], np.maximum(1, bars[:, 5] * 1000)
    cutoff = 1440
    first_day = volume[:cutoff // horizon * horizon].reshape(-1, horizon)
    profile = np.median(first_day, axis=0)
    sigma = float(np.diff(np.log(opening[:cutoff])).std(ddof=1) * 10000)
    outcomes = {name: [] for name in policies}
    for start in range(cutoff, len(opening) - horizon, horizon):
        end = start + horizon
        base = generate_market(start, horizon, sigma)
        depth_scale = volume[start - 1:end - 1, None] / base.volume[:, None]
        observed = replace(
            base, mid=opening[start:end + 1], volume=volume[start:end],
            bid_depth=np.maximum(1, np.rint(base.bid_depth * depth_scale)),
            ask_depth=np.maximum(1, np.rint(base.ask_depth * depth_scale)),
        )
        for name, policy in policies.items():
            simulator = ExecutionSimulator(horizon=horizon, quantity=quantity, sigma_bps=sigma)
            obs, _ = simulator.reset(options={"market_path": observed, "volume_profile": profile})
            for _ in range(horizon):
                obs, _, _, _, result = simulator.step(policy(simulator, obs))
            if result["remaining"] != 0 or not np.isfinite(result["shortfall_bps"]):
                raise AssertionError("Execution episode failed accounting or liquidation.")
            outcomes[name].append(result)
    return {
        "source_sha256": digest(source / "minute.json"), "training_day_utc": "2025-01-06",
        "test_day_utc": "2025-01-07", "episodes": len(outcomes["TWAP"]),
        "horizon_minutes": horizon, "parent_quantity_btc": quantity / 1000,
        "frozen_checkpoint_sha256": digest(checkpoint) if checkpoint else None,
        "policies": {name: metrics(rows, outcomes["TWAP"]) for name, rows in outcomes.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("book", "pricing", "pairs", "execution"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.study == "execution":
        result = validate_execution(args.source, args.checkpoint)
    else:
        validators = {"book": validate_book, "pricing": validate_pricing, "pairs": validate_pairs}
        result = validators[args.study](args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {args.study}: {args.output}")


if __name__ == "__main__":
    main()
