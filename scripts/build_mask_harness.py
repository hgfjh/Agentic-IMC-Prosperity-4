import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, Trader
from datamodel import OrderDepth, Trade
from replay_utils import build_profiled_order_depth, get_path_profile


PRODUCTS = [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM]
DAY_END_TIMESTAMP = 100000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stress current trader on synthetic quote masking.")
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument("--output", type=Path, default=ROOT / "tasks" / "generated" / "mask_harness_summary.json")
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--path-profile", type=str, default="iid")
    return parser.parse_args()


def present(value: str) -> bool:
    return value not in ("", None)


def load_prices(path: Path) -> List[Dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle, delimiter=";"))


def load_trades(path: Path) -> Dict[Tuple[int, str], List[Trade]]:
    grouped: Dict[Tuple[int, str], List[Trade]] = defaultdict(list)
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            timestamp = int(float(row["timestamp"]))
            symbol = row["symbol"]
            grouped[(timestamp, symbol)].append(
                Trade(
                    symbol=symbol,
                    price=int(float(row["price"])),
                    quantity=int(float(row["quantity"])),
                    buyer=row.get("buyer") or None,
                    seller=row.get("seller") or None,
                    timestamp=timestamp,
                )
            )
    return grouped


def build_order_depth(row: Dict[str, str]) -> OrderDepth:
    depth = OrderDepth()
    for level in [1, 2, 3]:
        bid_price = row.get(f"bid_price_{level}")
        bid_volume = row.get(f"bid_volume_{level}")
        ask_price = row.get(f"ask_price_{level}")
        ask_volume = row.get(f"ask_volume_{level}")
        if present(bid_price) and present(bid_volume):
            depth.buy_orders[int(float(bid_price))] = int(float(bid_volume))
        if present(ask_price) and present(ask_volume):
            depth.sell_orders[int(float(ask_price))] = -abs(int(float(ask_volume)))
    return depth


def spread_bucket(spread: float) -> str:
    if spread <= 8.0:
        return "tight"
    if spread <= 14.0:
        return "normal"
    return "wide"


def sign(value: float, epsilon: float = 0.10) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def passive_quotes(orders) -> Tuple[int, int]:
    bid = None
    ask = None
    for order in orders:
        if order.quantity > 0:
            bid = order.price
        elif order.quantity < 0:
            ask = order.price
    return bid or 0, ask or 0


def summarize_bucket(bucket: Dict[str, float]) -> Dict[str, float]:
    count = int(bucket["count"])
    if count == 0:
        return {"count": 0}
    return {
        "count": count,
        "alpha_flip_rate": bucket["alpha_flips"] / count,
        "one_sided_flip_rate": bucket["one_sided_flips"] / count,
        "avg_target_abs_diff": bucket["target_abs_diff"] / count,
        "avg_bid_abs_diff": bucket["bid_abs_diff"] / count,
        "avg_ask_abs_diff": bucket["ask_abs_diff"] / count,
    }


def main() -> None:
    args = parse_args()
    trader = Trader()
    profile = get_path_profile(args.path_profile)
    summary: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    bucket_summary: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    price_files = sorted(args.prices_root.glob("prices_round_2_day_*.csv"))
    for price_path in price_files:
        day = price_path.stem.replace("prices_", "")
        trade_path = price_path.with_name(price_path.name.replace("prices_", "trades_"))
        trades = load_trades(trade_path)
        rows = load_prices(price_path)

        base_state: Dict[str, float] = {}
        seed_states = [dict() for _ in range(args.seeds)]
        rngs = [random.Random(seed) for seed in range(args.seeds)]
        profile_states = [dict() for _ in range(args.seeds)]

        for row in rows:
            product = row["product"]
            timestamp = int(row["timestamp"])
            order_depth = build_order_depth(row)
            snapshot = trader.build_snapshot(product, order_depth)
            if snapshot is None:
                continue

            base_state = trader.update_online_state(product, snapshot, trades[(timestamp, product)], [], base_state)
            if product == INTARIAN_PEPPER_ROOT:
                base_model = trader.model_pepper_root(timestamp, snapshot, 0, base_state)
            else:
                base_model = trader.model_osmium(timestamp, snapshot, 0, base_state)
            base_passive = trader.passive_orders(
                product,
                snapshot,
                base_model,
                timestamp,
                80,
                80,
                0,
            )
            base_bid, base_ask = passive_quotes(base_passive)
            base_alpha_sign = sign(base_model.alpha)
            bucket_key = f"{product}|one={snapshot.one_sided}|spread={spread_bucket(snapshot.spread)}"

            for index, rng in enumerate(rngs):
                current_state = seed_states[index]
                masked = build_profiled_order_depth(row, rng, profile, profile_states[index], args.mask_prob)
                masked_snapshot = trader.build_snapshot(product, masked)
                if masked_snapshot is None:
                    continue
                current_state = trader.update_online_state(
                    product,
                    masked_snapshot,
                    trades[(timestamp, product)],
                    [],
                    current_state,
                )
                if product == INTARIAN_PEPPER_ROOT:
                    masked_model = trader.model_pepper_root(timestamp, masked_snapshot, 0, current_state)
                else:
                    masked_model = trader.model_osmium(timestamp, masked_snapshot, 0, current_state)
                seed_states[index] = current_state

                masked_passive = trader.passive_orders(
                    product,
                    masked_snapshot,
                    masked_model,
                    timestamp,
                    80,
                    80,
                    0,
                )
                masked_bid, masked_ask = passive_quotes(masked_passive)
                masked_alpha_sign = sign(masked_model.alpha)

                product_stats = summary[product]
                product_stats["count"] += 1
                product_stats["alpha_flips"] += masked_alpha_sign != base_alpha_sign
                product_stats["one_sided_flips"] += masked_snapshot.one_sided != snapshot.one_sided
                product_stats["target_abs_diff"] += abs(masked_model.target_position - base_model.target_position)
                product_stats["bid_abs_diff"] += abs(masked_bid - base_bid)
                product_stats["ask_abs_diff"] += abs(masked_ask - base_ask)

                bucket_stats = bucket_summary[bucket_key]
                bucket_stats["count"] += 1
                bucket_stats["alpha_flips"] += masked_alpha_sign != base_alpha_sign
                bucket_stats["one_sided_flips"] += masked_snapshot.one_sided != snapshot.one_sided
                bucket_stats["target_abs_diff"] += abs(masked_model.target_position - base_model.target_position)
                bucket_stats["bid_abs_diff"] += abs(masked_bid - base_bid)
                bucket_stats["ask_abs_diff"] += abs(masked_ask - base_ask)

    output = {
        "metadata": {
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "path_profile": args.path_profile,
            "days": [path.name for path in price_files],
        },
        "product_summary": {product: summarize_bucket(stats) for product, stats in summary.items()},
        "bucket_summary": {key: summarize_bucket(stats) for key, stats in sorted(bucket_summary.items())},
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote mask harness summary to {args.output}")


if __name__ == "__main__":
    main()
