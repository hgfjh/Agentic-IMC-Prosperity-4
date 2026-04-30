import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import OrderDepth
from replay_utils import PATH_PROFILES, build_order_depth, build_timeline, load_prices, spread_bucket


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare raw Round 2 book shape vs synthetic path-profile shape.")
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--profiles", nargs="+", default=["iid", "sticky", "insert_lite", "restore_masked"])
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "path_profile_shape_report.json",
    )
    return parser.parse_args()


def bucket_name(depth: OrderDepth) -> str:
    bid_levels = len(depth.buy_orders)
    ask_levels = len(depth.sell_orders)
    if bid_levels and ask_levels:
        return "two_sided"
    if bid_levels or ask_levels:
        return "one_sided"
    return "empty"


def level_hist_key(levels: int) -> str:
    return str(max(0, min(3, levels)))


def update_shape(summary: DefaultDict[str, Dict[str, float]], product: str, depth: OrderDepth) -> None:
    bucket = bucket_name(depth)
    best_bid = max(depth.buy_orders) if depth.buy_orders else None
    best_ask = min(depth.sell_orders) if depth.sell_orders else None
    spread_key = spread_bucket(best_bid, best_ask) if bucket == "two_sided" else "one_sided"
    bid_levels = len(depth.buy_orders)
    ask_levels = len(depth.sell_orders)

    stats = summary[product]
    stats["steps"] += 1
    stats[f"bucket::{bucket}"] += 1
    stats[f"spread::{spread_key}"] += 1
    stats[f"bid_levels::{level_hist_key(bid_levels)}"] += 1
    stats[f"ask_levels::{level_hist_key(ask_levels)}"] += 1


def finalize_shape(summary: DefaultDict[str, Dict[str, float]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    finalized: Dict[str, Dict[str, Dict[str, float]]] = {}
    for product, raw_stats in sorted(summary.items()):
        steps = raw_stats.get("steps", 0.0)
        if steps <= 0:
            finalized[product] = {"steps": 0}
            continue
        bucket = {
            "two_sided": raw_stats.get("bucket::two_sided", 0.0) / steps,
            "one_sided": raw_stats.get("bucket::one_sided", 0.0) / steps,
            "empty": raw_stats.get("bucket::empty", 0.0) / steps,
        }
        spread = {
            "tight": raw_stats.get("spread::tight", 0.0) / steps,
            "normal": raw_stats.get("spread::normal", 0.0) / steps,
            "wide": raw_stats.get("spread::wide", 0.0) / steps,
            "one_sided": raw_stats.get("spread::one_sided", 0.0) / steps,
        }
        bid_levels = {level: raw_stats.get(f"bid_levels::{level}", 0.0) / steps for level in ["0", "1", "2", "3"]}
        ask_levels = {level: raw_stats.get(f"ask_levels::{level}", 0.0) / steps for level in ["0", "1", "2", "3"]}
        finalized[product] = {
            "steps": int(steps),
            "bucket": bucket,
            "spread": spread,
            "bid_levels": bid_levels,
            "ask_levels": ask_levels,
        }
    return finalized


def l1_distance(lhs: Dict[str, float], rhs: Dict[str, float]) -> float:
    keys = sorted(set(lhs) | set(rhs))
    return sum(abs(lhs.get(key, 0.0) - rhs.get(key, 0.0)) for key in keys)


def compare_shape(raw_shape: Dict[str, Dict], profile_shape: Dict[str, Dict]) -> Dict[str, object]:
    product_distances: Dict[str, Dict[str, float]] = {}
    total_distance = 0.0
    for product in sorted(raw_shape):
        raw_stats = raw_shape[product]
        profile_stats = profile_shape.get(product, {})
        bucket_distance = l1_distance(raw_stats.get("bucket", {}), profile_stats.get("bucket", {}))
        spread_distance = l1_distance(raw_stats.get("spread", {}), profile_stats.get("spread", {}))
        bid_level_distance = l1_distance(raw_stats.get("bid_levels", {}), profile_stats.get("bid_levels", {}))
        ask_level_distance = l1_distance(raw_stats.get("ask_levels", {}), profile_stats.get("ask_levels", {}))
        total = bucket_distance + spread_distance + bid_level_distance + ask_level_distance
        total_distance += total
        product_distances[product] = {
            "bucket_l1": bucket_distance,
            "spread_l1": spread_distance,
            "bid_level_l1": bid_level_distance,
            "ask_level_l1": ask_level_distance,
            "total_l1": total,
        }
    return {
        "product_distances": product_distances,
        "total_l1": total_distance,
    }


def load_raw_shape(prices_root: Path) -> Dict[str, Dict]:
    summary: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    price_paths = sorted(prices_root.glob("prices_round_2_day_*.csv"))
    if not price_paths:
        price_paths = sorted(prices_root.glob("prices_*.csv"))
    for price_path in price_paths:
        rows_by_timestamp = load_prices(price_path)
        for product_rows in rows_by_timestamp.values():
            for product, row in product_rows.items():
                update_shape(summary, product, build_order_depth(row))
    return finalize_shape(summary)


def load_profile_shape(prices_root: Path, mask_prob: float, profile: str, seeds: int) -> Dict[str, Dict]:
    summary: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for seed in range(seeds):
        timeline = build_timeline(prices_root, mask_prob, seed, profile)
        for item in timeline:
            for product, depth in item["order_depths"].items():
                update_shape(summary, product, depth)
    return finalize_shape(summary)


def main() -> None:
    args = parse_args()
    raw_shape = load_raw_shape(args.prices_root)
    profile_summaries: Dict[str, Dict] = {}
    ranking: List[Dict[str, object]] = []

    for profile in args.profiles:
        if profile not in PATH_PROFILES:
            raise ValueError(f"Unknown profile {profile}")
        profile_shape = load_profile_shape(args.prices_root, args.mask_prob, profile, args.seeds)
        comparison = compare_shape(raw_shape, profile_shape)
        profile_summaries[profile] = {
            "shape": profile_shape,
            "comparison": comparison,
        }
        ranking.append({"profile": profile, "total_l1": comparison["total_l1"]})

    ranking.sort(key=lambda item: item["total_l1"])
    output = {
        "metadata": {
            "prices_root": str(args.prices_root),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "profiles": args.profiles,
        },
        "raw_shape": raw_shape,
        "profile_summaries": profile_summaries,
        "ranking": ranking,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote path profile shape report to {args.output}")


if __name__ == "__main__":
    main()
