import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Observation, OrderDepth, Trade, TradingState
from replay_utils import (
    ASH_COATED_OSMIUM,
    INTARIAN_PEPPER_ROOT,
    PRODUCTS,
    apply_fills,
    apply_fills_to_lots_with_fragments,
    attribute_lot_carry,
    attribute_lot_forced_exit,
    attribute_lot_state,
    build_timeline,
    copy_depth,
    liquidate_positions,
    load_trader_class,
    simulate_immediate_fills,
    simulate_passive_fills,
    snapshot_bucket,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attribute proxy replay value/risk deltas by product state bucket.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument(
        "--challenger",
        type=Path,
        default=ROOT / "algorithm.py",
    )
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "proxy_bucket_attribution.json",
    )
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--top-buckets", type=int, default=8)
    parser.add_argument("--path-profile", type=str, default="iid")
    return parser.parse_args()


def record_fill_markouts(stats: Dict[str, float], fills: List[Trade], next_mid: float, fill_kind: str) -> None:
    qty_key = f"{fill_kind}_qty"
    pnl_key = f"{fill_kind}_markout_pnl"
    signed_key = f"{fill_kind}_signed_qty"
    for fill in fills:
        qty = abs(fill.quantity)
        sign = 1.0 if fill.buyer == "SUBMISSION" else -1.0
        stats[qty_key] += qty
        stats[signed_key] += sign * qty
        stats[pnl_key] += sign * qty * (next_mid - fill.price)
        stats["fill_count"] += 1


def record_fill_fragments(
    bucket_stats: DefaultDict[str, Dict[str, float]],
    fragments: List[Dict[str, object]],
    next_mid: float,
    fill_kind: str,
) -> None:
    qty_key = f"{fill_kind}_qty"
    pnl_key = f"{fill_kind}_markout_pnl"
    signed_key = f"{fill_kind}_signed_qty"
    for fragment in fragments:
        signed_qty = int(fragment["signed_qty"])
        qty = abs(signed_qty)
        bucket = str(fragment["origin_bucket"])
        stats = bucket_stats[bucket]
        stats[qty_key] += qty
        stats[signed_key] += signed_qty
        stats[pnl_key] += signed_qty * (next_mid - float(fragment["price"]))


def finalize_bucket(stats: Dict[str, float]) -> Dict[str, float]:
    steps = int(stats.get("steps", 0))
    attribution_steps = int(stats.get("attribution_steps", 0))
    denom = max(steps, attribution_steps)
    if denom == 0:
        return {"steps": 0}
    taker_qty = stats.get("taker_qty", 0.0)
    passive_qty = stats.get("passive_qty", 0.0)
    taker_signed_qty = stats.get("taker_signed_qty", 0.0)
    passive_signed_qty = stats.get("passive_signed_qty", 0.0)
    taker_markout_pnl = stats.get("taker_markout_pnl", 0.0)
    passive_markout_pnl = stats.get("passive_markout_pnl", 0.0)
    inventory_carry_pnl = stats.get("inventory_carry_pnl", 0.0)
    forced_exit_pnl = stats.get("forced_exit_pnl", 0.0)
    fill_count = stats.get("fill_count", 0.0)
    abs_position_sum = stats.get("abs_position_sum", 0.0)
    max_abs_position = stats.get("max_abs_position", 0.0)
    total_fill_qty = taker_qty + passive_qty
    total_edge = taker_markout_pnl + passive_markout_pnl + inventory_carry_pnl + forced_exit_pnl
    return {
        "steps": steps,
        "attribution_steps": attribution_steps,
        "fill_count": int(fill_count),
        "taker_qty": taker_qty,
        "passive_qty": passive_qty,
        "taker_signed_qty": taker_signed_qty,
        "passive_signed_qty": passive_signed_qty,
        "taker_markout_pnl": taker_markout_pnl,
        "passive_markout_pnl": passive_markout_pnl,
        "inventory_carry_pnl": inventory_carry_pnl,
        "forced_exit_pnl": forced_exit_pnl,
        "total_edge_pnl": total_edge,
        "avg_abs_position": abs_position_sum / denom,
        "max_abs_position": max_abs_position,
        "avg_total_fill_qty_per_step": total_fill_qty / denom,
    }


def bucket_diff(challenger_stats: Dict[str, float], baseline_stats: Dict[str, float]) -> Dict[str, float]:
    keys = [
        "steps",
        "attribution_steps",
        "fill_count",
        "taker_qty",
        "passive_qty",
        "taker_signed_qty",
        "passive_signed_qty",
        "taker_markout_pnl",
        "passive_markout_pnl",
        "inventory_carry_pnl",
        "forced_exit_pnl",
        "total_edge_pnl",
        "avg_abs_position",
        "max_abs_position",
        "avg_total_fill_qty_per_step",
    ]
    return {key: challenger_stats.get(key, 0.0) - baseline_stats.get(key, 0.0) for key in keys}


def run_bucket_replay(trader_cls, timeline: List[Dict], queue_share: float) -> Dict[str, Dict[str, float]]:
    trader = trader_cls()
    trader_data = ""
    positions = {product: 0 for product in PRODUCTS}
    cash = {product: 0.0 for product in PRODUCTS}
    lots_by_product = {product: [] for product in PRODUCTS}
    own_trades = {product: [] for product in PRODUCTS}
    bucket_stats: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    previous_item = None

    for index, current in enumerate(timeline):
        if current["reset"] and previous_item is not None:
            mark_prices = previous_item["mids"]
            exit_prices = {}
            for product in PRODUCTS:
                depth = previous_item["order_depths"].get(product, OrderDepth())
                mark_price = mark_prices.get(product, 0.0)
                if positions.get(product, 0) > 0:
                    exit_prices[product] = float(max(depth.buy_orders)) if depth.buy_orders else mark_price - 2.0
                elif positions.get(product, 0) < 0:
                    exit_prices[product] = float(min(depth.sell_orders)) if depth.sell_orders else mark_price + 2.0
            attribute_lot_forced_exit(bucket_stats, lots_by_product, exit_prices, mark_prices)
            liquidation = liquidate_positions(positions, cash, previous_item["order_depths"], previous_item["mids"])
            lots_by_product = {product: [] for product in PRODUCTS}
        if current["reset"]:
            trader_data = ""
            positions = {product: 0 for product in PRODUCTS}
            own_trades = {product: [] for product in PRODUCTS}
        timestamp = current["timestamp"]
        next_item = timeline[index + 1] if index + 1 < len(timeline) else None
        state = TradingState(
            traderData=trader_data,
            timestamp=timestamp,
            listings={},
            order_depths=current["order_depths"],
            own_trades=own_trades,
            market_trades=current["market_trades"],
            position=dict(positions),
            observations=Observation({}, {}),
        )
        orders_by_product, _, trader_data = trader.run(state)

        next_own_trades = {product: [] for product in PRODUCTS}
        carry_price_deltas = {}
        origin_bucket_by_product = {}
        for product in PRODUCTS:
            depth = current["order_depths"].get(product, OrderDepth())
            bucket_key = f"{product}|{snapshot_bucket(depth)}"
            stats = bucket_stats[bucket_key]
            stats["steps"] += 1
            origin_bucket_by_product[product] = bucket_key

            fills, resting, _, _ = simulate_immediate_fills(
                product,
                orders_by_product.get(product, []),
                copy_depth(depth),
                timestamp,
            )
            next_depth = next_item["order_depths"].get(product) if next_item else None
            next_trades = next_item["market_trades"].get(product, []) if next_item else []
            passive_fills, _ = simulate_passive_fills(
                product,
                resting,
                next_depth,
                next_trades,
                timestamp,
                next_item["timestamp"] if next_item else timestamp,
                queue_share,
            )

            next_mid = (next_item["mids"].get(product) if next_item else current["mids"].get(product, 0.0)) or 0.0
            current_mid = current["mids"].get(product, 0.0)
            all_fills = fills + passive_fills
            apply_fills(positions, cash, all_fills)
            taker_fragments = apply_fills_to_lots_with_fragments(lots_by_product, fills, origin_bucket_by_product)
            passive_fragments = apply_fills_to_lots_with_fragments(
                lots_by_product, passive_fills, origin_bucket_by_product
            )
            record_fill_fragments(bucket_stats, taker_fragments, next_mid, "taker")
            record_fill_fragments(bucket_stats, passive_fragments, next_mid, "passive")
            stats["fill_count"] += len(all_fills)
            next_own_trades[product] = all_fills

            carry_price_deltas[product] = next_mid - current_mid

        attribute_lot_carry(bucket_stats, lots_by_product, carry_price_deltas)
        attribute_lot_state(bucket_stats, lots_by_product)
        own_trades = next_own_trades
        previous_item = current

    if previous_item is not None:
        mark_prices = previous_item["mids"]
        exit_prices = {}
        for product in PRODUCTS:
            depth = previous_item["order_depths"].get(product, OrderDepth())
            mark_price = mark_prices.get(product, 0.0)
            if positions.get(product, 0) > 0:
                exit_prices[product] = float(max(depth.buy_orders)) if depth.buy_orders else mark_price - 2.0
            elif positions.get(product, 0) < 0:
                exit_prices[product] = float(min(depth.sell_orders)) if depth.sell_orders else mark_price + 2.0
        attribute_lot_forced_exit(bucket_stats, lots_by_product, exit_prices, mark_prices)
        liquidation = liquidate_positions(positions, cash, previous_item["order_depths"], previous_item["mids"])

    return {bucket: dict(stats) for bucket, stats in sorted(bucket_stats.items())}


def sorted_bucket_deltas(bucket_deltas: Dict[str, Dict[str, float]], top_n: int) -> Dict[str, List[Dict[str, float]]]:
    rows = [{"bucket": bucket, **stats} for bucket, stats in bucket_deltas.items()]
    rows.sort(key=lambda row: row["total_edge_pnl"], reverse=True)
    positive = [row for row in rows if row["total_edge_pnl"] > 0][:top_n]
    negative = sorted((row for row in rows if row["total_edge_pnl"] < 0), key=lambda row: row["total_edge_pnl"])[:top_n]
    pepper_positive = [
        row for row in positive if row["bucket"].startswith(f"{INTARIAN_PEPPER_ROOT}|")
    ][:top_n]
    pepper_negative = [
        row for row in negative if row["bucket"].startswith(f"{INTARIAN_PEPPER_ROOT}|")
    ][:top_n]
    osmium_positive = [
        row for row in positive if row["bucket"].startswith(f"{ASH_COATED_OSMIUM}|")
    ][:top_n]
    osmium_negative = [
        row for row in negative if row["bucket"].startswith(f"{ASH_COATED_OSMIUM}|")
    ][:top_n]
    return {
        "top_positive": positive,
        "top_negative": negative,
        "pepper_positive": pepper_positive,
        "pepper_negative": pepper_negative,
        "osmium_positive": osmium_positive,
        "osmium_negative": osmium_negative,
    }


def main() -> None:
    args = parse_args()
    baseline_cls = load_trader_class(args.baseline, "baseline_bucket_mod")
    challenger_cls = load_trader_class(args.challenger, "challenger_bucket_mod")

    baseline_seed_summaries: List[Dict[str, Dict[str, float]]] = []
    challenger_seed_summaries: List[Dict[str, Dict[str, float]]] = []
    aggregated_baseline: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    aggregated_challenger: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for seed in range(args.seeds):
        timeline = build_timeline(args.prices_root, args.mask_prob, seed, args.path_profile)
        baseline_raw = run_bucket_replay(baseline_cls, timeline, args.queue_share)
        challenger_raw = run_bucket_replay(challenger_cls, timeline, args.queue_share)
        baseline_seed_summaries.append(
            {"seed": seed, "buckets": {bucket: finalize_bucket(stats) for bucket, stats in baseline_raw.items()}}
        )
        challenger_seed_summaries.append(
            {"seed": seed, "buckets": {bucket: finalize_bucket(stats) for bucket, stats in challenger_raw.items()}}
        )

        for bucket, stats in baseline_raw.items():
            for key, value in stats.items():
                if key == "max_abs_position":
                    aggregated_baseline[bucket][key] = max(aggregated_baseline[bucket].get(key, 0.0), value)
                else:
                    aggregated_baseline[bucket][key] += value
        for bucket, stats in challenger_raw.items():
            for key, value in stats.items():
                if key == "max_abs_position":
                    aggregated_challenger[bucket][key] = max(aggregated_challenger[bucket].get(key, 0.0), value)
                else:
                    aggregated_challenger[bucket][key] += value

    baseline_buckets = {bucket: finalize_bucket(stats) for bucket, stats in sorted(aggregated_baseline.items())}
    challenger_buckets = {bucket: finalize_bucket(stats) for bucket, stats in sorted(aggregated_challenger.items())}
    all_buckets = sorted(set(baseline_buckets) | set(challenger_buckets))
    delta_buckets = {
        bucket: bucket_diff(challenger_buckets.get(bucket, {}), baseline_buckets.get(bucket, {}))
        for bucket in all_buckets
    }

    ranked = sorted_bucket_deltas(delta_buckets, args.top_buckets)
    gates = {
        "best_pepper_bucket_edge_delta": ranked["pepper_positive"][0]["total_edge_pnl"] if ranked["pepper_positive"] else 0.0,
        "best_osmium_bucket_edge_delta": ranked["osmium_positive"][0]["total_edge_pnl"] if ranked["osmium_positive"] else 0.0,
        "worst_osmium_bucket_edge_delta": ranked["osmium_negative"][0]["total_edge_pnl"] if ranked["osmium_negative"] else 0.0,
        "worst_pepper_bucket_edge_delta": ranked["pepper_negative"][0]["total_edge_pnl"] if ranked["pepper_negative"] else 0.0,
        "positive_bucket_count": sum(1 for stats in delta_buckets.values() if stats["total_edge_pnl"] > 0),
        "negative_bucket_count": sum(1 for stats in delta_buckets.values() if stats["total_edge_pnl"] < 0),
    }
    gates["cross_product_containment_pass"] = gates["worst_pepper_bucket_edge_delta"] >= 0.0
    gates["osmium_incremental_edge_pass"] = gates["best_osmium_bucket_edge_delta"] > 0.0
    gates["pepper_incremental_edge_pass"] = gates["best_pepper_bucket_edge_delta"] > 0.0

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "challenger": str(args.challenger),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "path_profile": args.path_profile,
        },
        "baseline_bucket_summary": baseline_buckets,
        "challenger_bucket_summary": challenger_buckets,
        "delta_bucket_summary": delta_buckets,
        "ranked_deltas": ranked,
        "gates": gates,
        "baseline_seed_summaries": baseline_seed_summaries,
        "challenger_seed_summaries": challenger_seed_summaries,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote proxy bucket attribution to {args.output}")


if __name__ == "__main__":
    main()
