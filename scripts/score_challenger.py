import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Observation, Order, OrderDepth, Trade, TradingState

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
PRODUCTS = [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score challenger drift against a baseline on local Round 2 books.")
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
        default=ROOT / "tasks" / "generated" / "challenger_scorecard.json",
    )
    parser.add_argument("--expect-pepper-unchanged", action="store_true")
    return parser.parse_args()


def load_trader_class(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load trader from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Trader


def present(value: str) -> bool:
    return value not in ("", None)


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


def order_tuples(orders: List[Order]) -> List[Tuple[int, int]]:
    return sorted((order.price, order.quantity) for order in orders)


def spread_bucket(best_bid: int | None, best_ask: int | None) -> str:
    if best_bid is None or best_ask is None:
        return "tight"
    spread = best_ask - best_bid
    if spread <= 8:
        return "tight"
    if spread <= 14:
        return "normal"
    return "wide"


def snapshot_bucket(order_depth: OrderDepth) -> str:
    best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
    best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
    if best_bid is not None and best_ask is not None:
        one_sided = 0
    elif best_bid is not None:
        one_sided = 1
    else:
        one_sided = -1
    return f"one={one_sided}|spread={spread_bucket(best_bid, best_ask)}"


def marketable_counts(order_depth: OrderDepth, orders: List[Order]) -> Tuple[int, int]:
    best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
    best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
    marketable_buy = 0
    marketable_sell = 0
    for order in orders:
        if order.quantity > 0 and best_ask is not None and order.price >= best_ask:
            marketable_buy += order.quantity
        if order.quantity < 0 and best_bid is not None and order.price <= best_bid:
            marketable_sell += -order.quantity
    return marketable_buy, marketable_sell


def accumulate(stats: Dict[str, float], old_orders: List[Order], new_orders: List[Order], order_depth: OrderDepth) -> None:
    old_tuples = order_tuples(old_orders)
    new_tuples = order_tuples(new_orders)
    stats["count"] += 1
    if old_tuples != new_tuples:
        stats["diffs"] += 1

    old_by_side = {
        "buy": [item for item in old_tuples if item[1] > 0],
        "sell": [item for item in old_tuples if item[1] < 0],
    }
    new_by_side = {
        "buy": [item for item in new_tuples if item[1] > 0],
        "sell": [item for item in new_tuples if item[1] < 0],
    }
    for side in ["buy", "sell"]:
        old_list = old_by_side[side]
        new_list = new_by_side[side]
        max_len = max(len(old_list), len(new_list))
        for index in range(max_len):
            old_price, old_qty = old_list[index] if index < len(old_list) else (0, 0)
            new_price, new_qty = new_list[index] if index < len(new_list) else (0, 0)
            stats["abs_price_diff_sum"] += abs(new_price - old_price)
            stats["abs_qty_diff_sum"] += abs(new_qty - old_qty)

    old_marketable_buy, old_marketable_sell = marketable_counts(order_depth, old_orders)
    new_marketable_buy, new_marketable_sell = marketable_counts(order_depth, new_orders)
    stats["marketable_buy_diff_sum"] += abs(new_marketable_buy - old_marketable_buy)
    stats["marketable_sell_diff_sum"] += abs(new_marketable_sell - old_marketable_sell)


def finalize(stats: Dict[str, float]) -> Dict[str, float]:
    count = int(stats["count"])
    if count == 0:
        return {"count": 0}
    return {
        "count": count,
        "diff_rate": stats["diffs"] / count,
        "avg_abs_price_diff": stats["abs_price_diff_sum"] / count,
        "avg_abs_qty_diff": stats["abs_qty_diff_sum"] / count,
        "avg_marketable_buy_diff": stats["marketable_buy_diff_sum"] / count,
        "avg_marketable_sell_diff": stats["marketable_sell_diff_sum"] / count,
    }


def main() -> None:
    args = parse_args()
    baseline_cls = load_trader_class(args.baseline, "baseline_mod")
    challenger_cls = load_trader_class(args.challenger, "challenger_mod")

    overall: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    bucketed: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    pepper_drift_count = 0
    pepper_count = 0

    price_files = sorted(args.prices_root.glob("prices_round_2_day_*.csv"))
    if not price_files:
        price_files = sorted(args.prices_root.glob("prices_*.csv"))
    for price_path in price_files:
        trade_path = price_path.with_name(price_path.name.replace("prices_", "trades_"))
        trades = load_trades(trade_path)
        rows_by_timestamp: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
        with price_path.open() as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row in reader:
                rows_by_timestamp[int(row["timestamp"])][row["product"]] = row

        baseline = baseline_cls()
        challenger = challenger_cls()
        baseline_data = ""
        challenger_data = ""

        for timestamp in sorted(rows_by_timestamp):
            order_depths: Dict[str, OrderDepth] = {}
            market_trades: Dict[str, List[Trade]] = {}
            for product in PRODUCTS:
                row = rows_by_timestamp[timestamp].get(product)
                if row is None:
                    continue
                order_depths[product] = build_order_depth(row)
                market_trades[product] = trades[(timestamp, product)]

            common_state = {
                "timestamp": timestamp,
                "listings": {},
                "order_depths": order_depths,
                "own_trades": {product: [] for product in PRODUCTS},
                "market_trades": market_trades,
                "position": {},
                "observations": Observation({}, {}),
            }
            baseline_state = TradingState(traderData=baseline_data, **common_state)
            challenger_state = TradingState(traderData=challenger_data, **common_state)

            baseline_orders, _, baseline_data = baseline.run(baseline_state)
            challenger_orders, _, challenger_data = challenger.run(challenger_state)

            for product, order_depth in order_depths.items():
                old_orders = baseline_orders.get(product, [])
                new_orders = challenger_orders.get(product, [])
                accumulate(overall[product], old_orders, new_orders, order_depth)
                bucket_key = f"{product}|{snapshot_bucket(order_depth)}"
                accumulate(bucketed[bucket_key], old_orders, new_orders, order_depth)
                if product == INTARIAN_PEPPER_ROOT:
                    pepper_count += 1
                    if order_tuples(old_orders) != order_tuples(new_orders):
                        pepper_drift_count += 1

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "challenger": str(args.challenger),
            "days": [path.name for path in price_files],
            "expect_pepper_unchanged": args.expect_pepper_unchanged,
        },
        "product_summary": {product: finalize(stats) for product, stats in overall.items()},
        "bucket_summary": {bucket: finalize(stats) for bucket, stats in sorted(bucketed.items())},
        "gates": {
            "pepper_diff_rate": pepper_drift_count / pepper_count if pepper_count else 0.0,
            "pepper_gate_pass": (pepper_drift_count == 0) if args.expect_pepper_unchanged else None,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote challenger scorecard to {args.output}")


if __name__ == "__main__":
    main()
