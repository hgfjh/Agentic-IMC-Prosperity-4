import argparse
import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Listing, Observation, Order, OrderDepth, Trade, TradingState


HYDROGEL_PACK = "HYDROGEL_PACK"
VELVETFRUIT_EXTRACT = "VELVETFRUIT_EXTRACT"
OPTION_PRODUCTS = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)
PRODUCTS = (HYDROGEL_PACK, VELVETFRUIT_EXTRACT, *OPTION_PRODUCTS)
LIMITS = {
    HYDROGEL_PACK: 200,
    VELVETFRUIT_EXTRACT: 200,
    **{product: 300 for product in OPTION_PRODUCTS},
}
TAIL_PRODUCTS = {"VEV_6000", "VEV_6500"}
ALT_PRODUCTS = {HYDROGEL_PACK, VELVETFRUIT_EXTRACT}
ORDER_INTENT_SAMPLE_LIMIT = 120
DEEP_PAIR_PROXY_FILL_PROB = 49.0 / 54.0
DEEP_PAIR_PROXY_QTY_RATIO = 52.0 / 66.0


def pnl_path_metrics(pnl_path: List[float]) -> Dict[str, float]:
    returns = [pnl_path[index] - pnl_path[index - 1] for index in range(1, len(pnl_path))]
    count = len(returns)
    if count == 0:
        return {
            "pnl_return_count": 0,
            "pnl_return_sum": 0.0,
            "pnl_return_square_sum": 0.0,
            "pnl_downside_count": 0,
            "pnl_downside_square_sum": 0.0,
            "sharpe_proxy": 0.0,
            "sortino_proxy": 0.0,
        }
    mean_return = sum(returns) / count
    variance = sum((value - mean_return) ** 2 for value in returns) / max(1, count - 1)
    downside_values = [value for value in returns if value < 0.0]
    downside_square_sum = sum(value * value for value in downside_values)
    downside = math.sqrt(downside_square_sum / len(downside_values)) if downside_values else 0.0
    stdev = math.sqrt(variance)
    return {
        "pnl_return_count": count,
        "pnl_return_sum": sum(returns),
        "pnl_return_square_sum": sum(value * value for value in returns),
        "pnl_downside_count": len(downside_values),
        "pnl_downside_square_sum": downside_square_sum,
        "sharpe_proxy": mean_return / stdev if stdev > 0.0 else 0.0,
        "sortino_proxy": mean_return / downside if downside > 0.0 else 0.0,
    }


def combine_path_metrics(results: List[Dict]) -> Dict[str, float]:
    count = sum(int(result.get("pnl_return_count", 0)) for result in results)
    return_sum = sum(float(result.get("pnl_return_sum", 0.0)) for result in results)
    square_sum = sum(float(result.get("pnl_return_square_sum", 0.0)) for result in results)
    downside_count = sum(int(result.get("pnl_downside_count", 0)) for result in results)
    downside_square_sum = sum(float(result.get("pnl_downside_square_sum", 0.0)) for result in results)
    if count <= 0:
        return {
            "pnl_return_count": 0,
            "sharpe_proxy": 0.0,
            "sortino_proxy": 0.0,
            "return_stdev_proxy": 0.0,
            "downside_stdev_proxy": 0.0,
        }
    mean_return = return_sum / count
    variance = max(0.0, (square_sum - count * mean_return * mean_return) / max(1, count - 1))
    stdev = math.sqrt(variance)
    downside = math.sqrt(downside_square_sum / downside_count) if downside_count > 0 else 0.0
    return {
        "pnl_return_count": count,
        "sharpe_proxy": mean_return / stdev if stdev > 0.0 else 0.0,
        "sortino_proxy": mean_return / downside if downside > 0.0 else 0.0,
        "return_stdev_proxy": stdev,
        "downside_stdev_proxy": downside,
    }


def parse_args(
    *,
    default_round: int = 3,
    default_prices_root: Optional[Path] = None,
    default_days: Optional[List[int]] = None,
    default_output: Optional[Path] = None,
    default_market_trade_lag: int = 0,
    description: Optional[str] = None,
) -> argparse.Namespace:
    default_prices_root = default_prices_root or ROOT / f"ROUND_{default_round}"
    default_days = default_days or ([1, 2, 3] if default_round == 4 else [0, 1, 2])
    default_output = default_output or ROOT / "tasks" / "generated" / f"round{default_round}_replay.json"
    parser = argparse.ArgumentParser(description=description or f"Round {default_round} replay and attribution harness.")
    parser.add_argument("--candidate", type=Path, default=ROOT / "algorithm.py")
    parser.add_argument("--prices-root", type=Path, default=default_prices_root)
    parser.add_argument("--round", dest="round_number", type=int, default=default_round, choices=[3, 4])
    parser.add_argument("--days", nargs="+", type=int, default=default_days)
    parser.add_argument("--variant", default="current", choices=["current", "no_5100", "parity_only", "no_5000", "no_tails"])
    parser.add_argument("--passive", action="store_true")
    parser.add_argument("--queue-share", type=float, default=0.25)
    parser.add_argument("--timestamp-max", type=int, default=None)
    parser.add_argument("--market-trade-lag", type=int, default=default_market_trade_lag)
    parser.add_argument(
        "--deep-pair-proxy-fills",
        action="store_true",
        help="Apply hidden deep-pair passive fills inferred from VEV_4000 fills; otherwise emit shadow diagnostics only.",
    )
    parser.add_argument("--deep-pair-proxy-qty-ratio", type=float, default=DEEP_PAIR_PROXY_QTY_RATIO)
    parser.add_argument("--deep-pair-proxy-fill-prob", type=float, default=DEEP_PAIR_PROXY_FILL_PROB)
    parser.add_argument("--deep-pair-proxy-confidence", type=float, default=1.0)
    parser.add_argument("--hidden-4500-prior", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def load_trader_module(path: Path):
    spec = importlib.util.spec_from_file_location("round3_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_hidden_4500_prior(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if path is None:
        return None
    data = json.loads(path.read_text())
    prior: Dict[str, Any] = {
        "qty_ratio": DEEP_PAIR_PROXY_QTY_RATIO,
        "fill_probability": DEEP_PAIR_PROXY_FILL_PROB,
        "relation_fill_rates": {},
        "source": str(path),
    }
    recommended = data.get("recommended_proxy") if isinstance(data, dict) else None
    aggregate = data.get("aggregate") if isinstance(data, dict) else None
    summary = data.get("summary") if isinstance(data, dict) else None
    if isinstance(recommended, dict):
        prior["qty_ratio"] = float(recommended.get("qty_ratio", prior["qty_ratio"]))
        prior["fill_probability"] = float(recommended.get("fill_probability", prior["fill_probability"]))
    if isinstance(aggregate, dict):
        if "target_qty_per_source_qty" in aggregate:
            prior["qty_ratio"] = float(aggregate["target_qty_per_source_qty"])
        if "target_given_source_event_probability" in aggregate:
            prior["fill_probability"] = float(aggregate["target_given_source_event_probability"])
    if isinstance(summary, dict):
        by_relation = ((summary.get("by_product_relation") or {}).get("VEV_4500") or {})
        rates: Dict[str, float] = {}
        for relation_key, bucket in by_relation.items():
            if isinstance(bucket, dict):
                submitted = float(bucket.get("submitted_qty", 0.0))
                filled = float(bucket.get("filled_qty", 0.0))
                if submitted > 0:
                    rates[str(relation_key)] = filled / submitted
        prior["relation_fill_rates"] = rates
    return prior


def candidate_source_identity(path: Path) -> Dict[str, object]:
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    canonical_final_newline = lf.rstrip(b"\n") + b"\n"
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "normalized_final_newline_sha256": hashlib.sha256(canonical_final_newline).hexdigest(),
        "raw_size_bytes": len(raw),
        "ends_with_newline": raw.endswith(b"\n"),
    }


def apply_variant(module, variant: str) -> None:
    limits = getattr(module, "INTERNAL_LIMITS", None)
    if not isinstance(limits, dict):
        return
    if variant == "no_5100":
        limits["VEV_5100"] = 0
    elif variant == "parity_only":
        for product in list(limits):
            if product not in ("VEV_4000", "VEV_4500"):
                limits[product] = 0
    elif variant == "no_5000":
        limits["VEV_5000"] = 0
    elif variant == "no_tails":
        limits["VEV_6000"] = 0
        limits["VEV_6500"] = 0


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


def load_prices(path: Path) -> Dict[int, Dict[str, Dict[str, str]]]:
    grouped: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            grouped[int(row["timestamp"])][row["product"]] = row
    return dict(sorted(grouped.items()))


def validate_loaded_products(prices: Dict[int, Dict[str, Dict[str, str]]], round_number: int, day: int) -> None:
    expected = set(PRODUCTS)
    discovered = {product for rows in prices.values() for product in rows}
    extra = sorted(discovered - expected)
    missing = sorted(expected - discovered)
    if extra or missing:
        raise ValueError(
            f"Round {round_number} day {day} product mismatch: extra={extra}, missing={missing}"
        )


def load_trades(path: Path) -> Dict[int, Dict[str, List[Trade]]]:
    grouped: Dict[int, Dict[str, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            timestamp = int(float(row["timestamp"]))
            product = row["symbol"]
            grouped[timestamp][product].append(
                Trade(
                    symbol=product,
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
    for level in (1, 2, 3):
        bid_price = row.get(f"bid_price_{level}")
        bid_volume = row.get(f"bid_volume_{level}")
        ask_price = row.get(f"ask_price_{level}")
        ask_volume = row.get(f"ask_volume_{level}")
        if present(bid_price) and present(bid_volume):
            depth.buy_orders[int(float(bid_price))] = int(float(bid_volume))
        if present(ask_price) and present(ask_volume):
            depth.sell_orders[int(float(ask_price))] = -abs(int(float(ask_volume)))
    return depth


def copy_depth(depth: OrderDepth) -> OrderDepth:
    copied = OrderDepth()
    copied.buy_orders = dict(depth.buy_orders)
    copied.sell_orders = dict(depth.sell_orders)
    return copied


def mids(rows: Dict[str, Dict[str, str]]) -> Dict[str, float]:
    return {product: float(row["mid_price"]) for product, row in rows.items()}


def validate_product_orders(product: str, position: int, orders: List[Order]) -> Tuple[bool, str]:
    buy_qty = sum(order.quantity for order in orders if order.quantity > 0)
    sell_qty = sum(-order.quantity for order in orders if order.quantity < 0)
    limit = LIMITS[product]
    if buy_qty > limit - position:
        return False, "buy_limit"
    if sell_qty > limit + position:
        return False, "sell_limit"
    return True, ""


def simulate_immediate(product: str, orders: List[Order], depth: OrderDepth, timestamp: int) -> Tuple[List[Trade], List[Order], int]:
    fills: List[Trade] = []
    resting: List[Order] = []
    taker_qty = 0
    buy_levels = sorted(depth.buy_orders.items(), reverse=True)
    sell_levels = sorted(depth.sell_orders.items())

    for order in orders:
        if order.quantity > 0:
            remaining = order.quantity
            updated_sells: List[Tuple[int, int]] = []
            for price, signed_volume in sell_levels:
                available = -signed_volume
                if remaining > 0 and price <= order.price:
                    fill_qty = min(remaining, available)
                    fills.append(Trade(product, price, fill_qty, buyer="SUBMISSION", seller="BOT", timestamp=timestamp))
                    remaining -= fill_qty
                    taker_qty += fill_qty
                    available -= fill_qty
                if available > 0:
                    updated_sells.append((price, -available))
            sell_levels = updated_sells
            if remaining > 0:
                resting.append(Order(product, order.price, remaining))
        elif order.quantity < 0:
            remaining = -order.quantity
            updated_buys: List[Tuple[int, int]] = []
            for price, available in buy_levels:
                if remaining > 0 and price >= order.price:
                    fill_qty = min(remaining, available)
                    fills.append(Trade(product, price, fill_qty, buyer="BOT", seller="SUBMISSION", timestamp=timestamp))
                    remaining -= fill_qty
                    taker_qty += fill_qty
                    available -= fill_qty
                if available > 0:
                    updated_buys.append((price, available))
            buy_levels = updated_buys
            if remaining > 0:
                resting.append(Order(product, order.price, -remaining))
    return fills, resting, taker_qty


def infer_passive_volume(trades: Iterable[Trade], side: str, price: int) -> int:
    volume = 0
    for trade in trades:
        qty = abs(trade.quantity)
        if side == "buy" and trade.price <= price:
            volume += qty
        elif side == "sell" and trade.price >= price:
            volume += qty
    return volume


def best_prices(depth: OrderDepth) -> Tuple[Optional[int], Optional[int]]:
    best_bid = max(depth.buy_orders) if depth.buy_orders else None
    best_ask = min(depth.sell_orders) if depth.sell_orders else None
    return best_bid, best_ask


def classify_order_relation(order: Order, best_bid: Optional[int], best_ask: Optional[int]) -> str:
    if order.quantity > 0:
        if best_ask is not None and order.price >= best_ask:
            return "cross_or_marketable_buy"
        if best_bid is not None and order.price == best_bid:
            return "at_best_bid"
        if best_bid is not None and best_ask is not None and best_bid < order.price < best_ask:
            return "inside_bid"
        if best_bid is not None and order.price < best_bid:
            return "below_best_bid"
        return "buy_other"
    if best_bid is not None and order.price <= best_bid:
        return "cross_or_marketable_sell"
    if best_ask is not None and order.price == best_ask:
        return "at_best_ask"
    if best_bid is not None and best_ask is not None and best_bid < order.price < best_ask:
        return "inside_ask"
    if best_ask is not None and order.price > best_ask:
        return "above_best_ask"
    return "sell_other"


def queue_ahead_at_price(order: Order, depth: OrderDepth) -> int:
    if order.quantity > 0:
        return max(0, int(depth.buy_orders.get(order.price, 0)))
    return max(0, -int(depth.sell_orders.get(order.price, 0)))


def fill_likelihood_class(product: str, relation: str) -> str:
    if relation.startswith("cross_or_marketable"):
        return "certain_visible_taker"
    if product in TAIL_PRODUCTS:
        return "unsupported_tail_passive"
    if product in ALT_PRODUCTS:
        return "unproven_alt_passive"
    if product == "VEV_4500" and relation in {"inside_bid", "inside_ask"}:
        return "hidden_pair_proxy_candidate"
    if relation in {"inside_bid", "inside_ask"}:
        return "sparse_official_passive"
    if relation in {"at_best_bid", "at_best_ask"}:
        return "zero_observed_at_best_passive"
    if relation in {"below_best_bid", "above_best_ask"}:
        return "away_from_touch_no_edge"
    return "unknown_passive"


def new_intent_bucket() -> Dict[str, float]:
    return {
        "orders": 0,
        "submitted_qty": 0,
        "queue_ahead_sum": 0,
        "public_volume_same_ts_at_or_through": 0,
        "public_volume_next_ts_at_or_through": 0,
        "marketable_qty": 0,
    }


def merge_intent_bucket(target: Dict[str, float], source: Dict[str, float]) -> None:
    for key, value in source.items():
        if isinstance(value, (int, float)):
            target[key] = target.get(key, 0) + value


def add_nested_intent(summary: Dict, keys: Tuple[str, ...], order_stats: Dict[str, float]) -> None:
    current = summary
    for key in keys[:-1]:
        current = current.setdefault(key, {})
    bucket = current.setdefault(keys[-1], new_intent_bucket())
    merge_intent_bucket(bucket, order_stats)


def record_order_intents(
    summary: Dict,
    samples: List[Dict],
    product: str,
    orders: List[Order],
    depth: OrderDepth,
    same_trades: List[Trade],
    next_trades: List[Trade],
    timestamp: int,
) -> None:
    best_bid, best_ask = best_prices(depth)
    for order in orders:
        side = "BUY" if order.quantity > 0 else "SELL"
        qty = abs(int(order.quantity))
        relation = classify_order_relation(order, best_bid, best_ask)
        likelihood = fill_likelihood_class(product, relation)
        same_volume = infer_passive_volume(same_trades, side.lower(), int(order.price))
        next_volume = infer_passive_volume(next_trades, side.lower(), int(order.price))
        order_stats = {
            "orders": 1,
            "submitted_qty": qty,
            "queue_ahead_sum": queue_ahead_at_price(order, depth),
            "public_volume_same_ts_at_or_through": same_volume,
            "public_volume_next_ts_at_or_through": next_volume,
            "marketable_qty": qty if relation.startswith("cross_or_marketable") else 0,
        }
        add_nested_intent(summary.setdefault("by_product", {}), (product,), order_stats)
        add_nested_intent(summary.setdefault("by_relation", {}), (relation,), order_stats)
        add_nested_intent(summary.setdefault("by_likelihood", {}), (likelihood,), order_stats)
        add_nested_intent(summary.setdefault("by_product_relation", {}), (product, relation), order_stats)
        add_nested_intent(summary.setdefault("by_product_likelihood", {}), (product, likelihood), order_stats)
        if len(samples) < ORDER_INTENT_SAMPLE_LIMIT:
            samples.append(
                {
                    "timestamp": timestamp,
                    "product": product,
                    "side": side,
                    "price": int(order.price),
                    "quantity_abs": qty,
                    "best_bid": best_bid,
                    "best_ask": best_ask,
                    "relation": relation,
                    "queue_ahead_at_price": order_stats["queue_ahead_sum"],
                    "public_volume_same_ts_at_or_through": same_volume,
                    "public_volume_next_ts_at_or_through": next_volume,
                    "fill_likelihood_class": likelihood,
                }
            )


def finalize_intent_summary(summary: Dict) -> Dict:
    def finalize_bucket(bucket: Dict) -> None:
        submitted = float(bucket.get("submitted_qty", 0.0))
        orders = float(bucket.get("orders", 0.0))
        if submitted > 0.0:
            bucket["avg_queue_ahead"] = float(bucket.get("queue_ahead_sum", 0.0)) / submitted
            bucket["same_public_overlap_ratio"] = float(bucket.get("public_volume_same_ts_at_or_through", 0.0)) / submitted
            bucket["next_public_overlap_ratio"] = float(bucket.get("public_volume_next_ts_at_or_through", 0.0)) / submitted
            bucket["marketable_qty_ratio"] = float(bucket.get("marketable_qty", 0.0)) / submitted
        if orders > 0.0:
            bucket["avg_order_size"] = submitted / orders

    def walk(node: Dict) -> None:
        if "submitted_qty" in node:
            finalize_bucket(node)
            return
        for value in node.values():
            if isinstance(value, dict):
                walk(value)

    for key in ("by_product", "by_relation", "by_likelihood", "by_product_relation", "by_product_likelihood"):
        walk(summary.setdefault(key, {}))
    return summary


def merge_intent_summaries(results: List[Dict]) -> Dict:
    merged: Dict = {
        "by_product": {},
        "by_relation": {},
        "by_likelihood": {},
        "by_product_relation": {},
        "by_product_likelihood": {},
    }

    def merge_node(target: Dict, source: Dict) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and "submitted_qty" not in value:
                merge_node(target.setdefault(key, {}), value)
            elif isinstance(value, dict):
                bucket = target.setdefault(key, new_intent_bucket())
                merge_intent_bucket(bucket, value)

    for result in results:
        summary = result.get("order_intent_summary", {})
        for key in merged:
            merge_node(merged[key], summary.get(key, {}))
    return finalize_intent_summary(merged)


def simulate_passive(
    product: str,
    resting: List[Order],
    next_depth: Optional[OrderDepth],
    next_trades: List[Trade],
    timestamp: int,
    queue_share: float,
) -> Tuple[List[Trade], int]:
    if not resting:
        return [], 0
    fills: List[Trade] = []
    fill_qty_total = 0
    next_best_bid = max(next_depth.buy_orders) if next_depth and next_depth.buy_orders else None
    next_best_ask = min(next_depth.sell_orders) if next_depth and next_depth.sell_orders else None

    for order in resting:
        if order.quantity > 0:
            if next_best_ask is not None and next_best_ask <= order.price:
                fill_qty = order.quantity
            else:
                fill_qty = min(order.quantity, int(round(infer_passive_volume(next_trades, "buy", order.price) * queue_share)))
            if fill_qty > 0:
                fills.append(Trade(product, order.price, fill_qty, buyer="SUBMISSION", seller="BOT", timestamp=timestamp))
                fill_qty_total += fill_qty
        elif order.quantity < 0:
            remaining = -order.quantity
            if next_best_bid is not None and next_best_bid >= order.price:
                fill_qty = remaining
            else:
                fill_qty = min(remaining, int(round(infer_passive_volume(next_trades, "sell", order.price) * queue_share)))
            if fill_qty > 0:
                fills.append(Trade(product, order.price, fill_qty, buyer="BOT", seller="SUBMISSION", timestamp=timestamp))
                fill_qty_total += fill_qty
    return fills, fill_qty_total


def fill_side_qty(fills: Iterable[Trade], side: str) -> int:
    total = 0
    for fill in fills:
        if side == "buy" and fill.buyer == "SUBMISSION":
            total += abs(int(fill.quantity))
        elif side == "sell" and fill.seller == "SUBMISSION":
            total += abs(int(fill.quantity))
    return total


def effective_pair_qty_ratio(qty_ratio: float, fill_prob: float = DEEP_PAIR_PROXY_FILL_PROB) -> float:
    if DEEP_PAIR_PROXY_FILL_PROB <= 0.0:
        return max(0.0, qty_ratio)
    return max(0.0, qty_ratio) * max(0.0, fill_prob) / DEEP_PAIR_PROXY_FILL_PROB


def calibrated_pair_room(
    sibling_qty: int,
    existing_qty: int,
    qty_ratio: float = DEEP_PAIR_PROXY_QTY_RATIO,
    fill_prob: float = DEEP_PAIR_PROXY_FILL_PROB,
    confidence: float = 1.0,
) -> int:
    raw_room = max(0, sibling_qty - existing_qty)
    if raw_room <= 0:
        return 0
    expected = raw_room * effective_pair_qty_ratio(qty_ratio, fill_prob) * max(0.0, confidence)
    return min(raw_room, int(round(expected)))


def simulate_deep_pair_proxy(
    product: str,
    resting: List[Order],
    sibling_fills: List[Trade],
    existing_fills: List[Trade],
    timestamp: int,
    qty_ratio: float = DEEP_PAIR_PROXY_QTY_RATIO,
    fill_prob: float = DEEP_PAIR_PROXY_FILL_PROB,
    confidence: float = 1.0,
) -> Tuple[List[Trade], int]:
    if product != "VEV_4500" or not resting or not sibling_fills:
        return [], 0
    buy_room = calibrated_pair_room(fill_side_qty(sibling_fills, "buy"), fill_side_qty(existing_fills, "buy"), qty_ratio, fill_prob, confidence)
    sell_room = calibrated_pair_room(fill_side_qty(sibling_fills, "sell"), fill_side_qty(existing_fills, "sell"), qty_ratio, fill_prob, confidence)
    fills: List[Trade] = []
    total = 0
    for order in resting:
        if order.quantity > 0 and buy_room > 0:
            qty = min(order.quantity, buy_room)
            fills.append(Trade(product, order.price, qty, buyer="SUBMISSION", seller="Mark 38", timestamp=timestamp))
            buy_room -= qty
            total += qty
        elif order.quantity < 0 and sell_room > 0:
            qty = min(-order.quantity, sell_room)
            fills.append(Trade(product, order.price, qty, buyer="Mark 38", seller="SUBMISSION", timestamp=timestamp))
            sell_room -= qty
            total += qty
    return fills, total


def hidden_4500_expected_score(
    resting: List[Order],
    depth: OrderDepth,
    sibling_fills: List[Trade],
    existing_fills: List[Trade],
    mark_mid: float,
    prior: Optional[Dict[str, Any]],
    confidence: float,
) -> Tuple[float, float]:
    if not prior or not resting:
        return 0.0, 0.0
    qty_ratio = effective_pair_qty_ratio(float(prior.get("qty_ratio", DEEP_PAIR_PROXY_QTY_RATIO)), float(prior.get("fill_probability", DEEP_PAIR_PROXY_FILL_PROB)))
    relation_rates = prior.get("relation_fill_rates") if isinstance(prior.get("relation_fill_rates"), dict) else {}
    buy_expected = max(0.0, (fill_side_qty(sibling_fills, "buy") - fill_side_qty(existing_fills, "buy")) * qty_ratio * confidence)
    sell_expected = max(0.0, (fill_side_qty(sibling_fills, "sell") - fill_side_qty(existing_fills, "sell")) * qty_ratio * confidence)
    best_bid, best_ask = best_prices(depth)
    total_qty = 0.0
    expected_pnl = 0.0
    for order in resting:
        side_expected = buy_expected if order.quantity > 0 else sell_expected
        relation_key = classify_order_relation(order, best_bid, best_ask)
        relation_expected = abs(order.quantity) * float(relation_rates.get(relation_key, 0.0)) * confidence
        qty = min(abs(order.quantity), max(side_expected, relation_expected))
        if qty <= 0.0:
            continue
        if order.quantity > 0:
            buy_expected = max(0.0, buy_expected - qty)
            unit_pnl = mark_mid - order.price
        else:
            sell_expected = max(0.0, sell_expected - qty)
            unit_pnl = order.price - mark_mid
        total_qty += qty
        expected_pnl += qty * unit_pnl
    return total_qty, expected_pnl


def apply_fills(positions: Dict[str, int], cash: Dict[str, float], fills: Iterable[Trade]) -> None:
    for fill in fills:
        qty = abs(fill.quantity)
        if fill.buyer == "SUBMISSION":
            positions[fill.symbol] += qty
            cash[fill.symbol] -= fill.price * qty
        elif fill.seller == "SUBMISSION":
            positions[fill.symbol] -= qty
            cash[fill.symbol] += fill.price * qty


def replay_day(
    trader_cls,
    prices_root: Path,
    day: int,
    passive: bool,
    queue_share: float,
    timestamp_max: Optional[int] = None,
    round_number: int = 3,
    market_trade_lag: int = 0,
    deep_pair_proxy_fills: bool = False,
    deep_pair_proxy_qty_ratio: float = DEEP_PAIR_PROXY_QTY_RATIO,
    deep_pair_proxy_fill_prob: float = DEEP_PAIR_PROXY_FILL_PROB,
    deep_pair_proxy_confidence: float = 1.0,
    hidden_4500_prior: Optional[Dict[str, Any]] = None,
) -> Dict:
    if market_trade_lag < 0:
        raise ValueError("market_trade_lag must be non-negative")
    prices = load_prices(prices_root / f"prices_round_{round_number}_day_{day}.csv")
    validate_loaded_products(prices, round_number, day)
    trades = load_trades(prices_root / f"trades_round_{round_number}_day_{day}.csv")
    timestamps = [timestamp for timestamp in prices if timestamp_max is None or timestamp <= timestamp_max]
    if not timestamps:
        raise ValueError(f"No timestamps selected for day {day} with timestamp_max={timestamp_max}")
    trader = trader_cls()
    trader_data = ""
    positions = {product: 0 for product in PRODUCTS}
    cash = {product: 0.0 for product in PRODUCTS}
    own_trades = {product: [] for product in PRODUCTS}
    pnl_path: List[float] = []
    stats = defaultdict(float)
    product_pnl_path: List[Dict[str, float]] = []
    max_abs_position = {product: 0 for product in PRODUCTS}
    order_intent_summary: Dict = {
        "by_product": {},
        "by_relation": {},
        "by_likelihood": {},
        "by_product_relation": {},
        "by_product_likelihood": {},
    }
    order_intent_samples: List[Dict] = []
    max_trader_data_len = len(trader_data)

    for index, timestamp in enumerate(timestamps):
        rows = prices[timestamp]
        order_depths = {product: build_order_depth(row) for product, row in rows.items()}
        market_trade_index = index - market_trade_lag
        market_trade_rows = trades[timestamps[market_trade_index]] if market_trade_index >= 0 else defaultdict(list)
        state = TradingState(
            traderData=trader_data,
            timestamp=timestamp,
            listings={product: Listing(product, product, "XIRECS") for product in rows},
            order_depths=order_depths,
            own_trades=own_trades,
            market_trades={product: market_trade_rows.get(product, []) for product in PRODUCTS},
            position=dict(positions),
            observations=Observation({}, {}),
        )
        orders_by_product, _, trader_data = trader.run(state)
        max_trader_data_len = max(max_trader_data_len, len(trader_data))
        next_rows = prices[timestamps[index + 1]] if index + 1 < len(timestamps) else None
        next_depths = {product: build_order_depth(row) for product, row in next_rows.items()} if next_rows else {}
        next_trades = trades[timestamps[index + 1]] if index + 1 < len(timestamps) else defaultdict(list)
        next_own_trades = {product: [] for product in PRODUCTS}
        passive_fills_by_product: Dict[str, List[Trade]] = {}

        for product in PRODUCTS:
            orders = list(orders_by_product.get(product, []))
            stats[f"{product}_order_count"] += len(orders)
            stats[f"{product}_submitted_qty"] += sum(abs(order.quantity) for order in orders)
            ok, reason = validate_product_orders(product, positions[product], orders)
            if not ok:
                stats["limit_violations"] += 1
                stats[f"{product}_{reason}"] += 1
                continue
            depth = copy_depth(order_depths.get(product, OrderDepth()))
            record_order_intents(
                order_intent_summary,
                order_intent_samples,
                product,
                orders,
                depth,
                trades[timestamp].get(product, []),
                next_trades.get(product, []),
                timestamp,
            )
            immediate_fills, resting, taker_qty = simulate_immediate(product, orders, depth, timestamp)
            passive_fills: List[Trade] = []
            passive_qty = 0
            if passive:
                passive_fills, passive_qty = simulate_passive(
                    product,
                    resting,
                    next_depths.get(product),
                    next_trades.get(product, []),
                    timestamp,
                    queue_share,
                )
                if product == "VEV_4500":
                    proxy_fills, proxy_qty = simulate_deep_pair_proxy(
                        product,
                        resting,
                        passive_fills_by_product.get("VEV_4000", []),
                        passive_fills,
                        timestamp,
                        deep_pair_proxy_qty_ratio,
                        deep_pair_proxy_fill_prob,
                        deep_pair_proxy_confidence,
                    )
                    if proxy_qty > 0:
                        stats[f"{product}_pair_proxy_shadow_qty"] += proxy_qty
                        stats[f"{product}_pair_proxy_shadow_count"] += len(proxy_fills)
                        if deep_pair_proxy_fills:
                            passive_fills.extend(proxy_fills)
                            passive_qty += proxy_qty
                            stats[f"{product}_pair_proxy_fill_qty"] += proxy_qty
                            stats[f"{product}_pair_proxy_fill_count"] += len(proxy_fills)
                    mark_mid = float(next_rows.get(product, rows[product])["mid_price"]) if next_rows else float(rows[product]["mid_price"])
                    expected_qty, expected_pnl = hidden_4500_expected_score(
                        resting,
                        depth,
                        passive_fills_by_product.get("VEV_4000", []),
                        passive_fills,
                        mark_mid,
                        hidden_4500_prior,
                        deep_pair_proxy_confidence,
                    )
                    stats[f"{product}_hidden_expected_fill_qty"] += expected_qty
                    stats[f"{product}_hidden_expected_pnl"] += expected_pnl
            all_fills = immediate_fills + passive_fills
            apply_fills(positions, cash, all_fills)
            next_own_trades[product] = all_fills
            passive_fills_by_product[product] = passive_fills
            stats[f"{product}_taker_qty"] += taker_qty
            stats[f"{product}_passive_rest_qty"] += sum(abs(order.quantity) for order in resting)
            stats[f"{product}_passive_fill_qty"] += passive_qty
            stats[f"{product}_fill_count"] += len(all_fills)
            for fill in all_fills:
                stats[f"{product}_fill_qty"] += abs(fill.quantity)
            max_abs_position[product] = max(max_abs_position[product], abs(positions[product]))

        own_trades = next_own_trades
        current_mids = mids(rows)
        product_pnl = {product: cash[product] + positions[product] * current_mids.get(product, 0.0) for product in PRODUCTS}
        product_pnl_path.append(product_pnl)
        pnl_path.append(sum(product_pnl.values()))

    final_rows = prices[timestamps[-1]]
    final_mids = mids(final_rows)
    product_pnl = {product: cash[product] + positions[product] * final_mids.get(product, 0.0) for product in PRODUCTS}
    peak = pnl_path[0] if pnl_path else 0.0
    max_drawdown = 0.0
    for value in pnl_path:
        peak = max(peak, value)
        max_drawdown = max(max_drawdown, peak - value)
    product_max_drawdown: Dict[str, float] = {}
    for product in PRODUCTS:
        values = [row.get(product, 0.0) for row in product_pnl_path]
        product_peak = values[0] if values else 0.0
        product_dd = 0.0
        for value in values:
            product_peak = max(product_peak, value)
            product_dd = max(product_dd, product_peak - value)
        product_max_drawdown[product] = product_dd
    passive_fill_ratio = {
        product: stats.get(f"{product}_passive_fill_qty", 0.0) / max(1.0, stats.get(f"{product}_passive_rest_qty", 0.0))
        for product in PRODUCTS
    }
    path_metrics = pnl_path_metrics(pnl_path)

    return {
        "day": day,
        "round": round_number,
        "market_trade_lag": market_trade_lag,
        "deep_pair_proxy_fills": deep_pair_proxy_fills,
        "deep_pair_proxy_qty_ratio": deep_pair_proxy_qty_ratio,
        "deep_pair_proxy_fill_prob": deep_pair_proxy_fill_prob,
        "deep_pair_proxy_confidence": deep_pair_proxy_confidence,
        "hidden_4500_prior_source": hidden_4500_prior.get("source") if hidden_4500_prior else None,
        "timestamp_first": timestamps[0],
        "timestamp_last": timestamps[-1],
        "timestamp_count": len(timestamps),
        "final_total_pnl": sum(product_pnl.values()),
        "product_pnl": product_pnl,
        "cash": cash,
        "end_positions": positions,
        "max_abs_position": max_abs_position,
        "max_drawdown": max_drawdown,
        "product_max_drawdown": product_max_drawdown,
        "passive_fill_ratio": passive_fill_ratio,
        "stats": dict(stats),
        "trader_data_len": len(trader_data),
        "final_trader_data_len": len(trader_data),
        "max_trader_data_len": max_trader_data_len,
        "order_intent_summary": finalize_intent_summary(order_intent_summary),
        "order_intent_samples": order_intent_samples,
        **path_metrics,
    }


def aggregate(results: List[Dict]) -> Dict:
    product_pnl = {product: 0.0 for product in PRODUCTS}
    product_max_drawdown = {product: 0.0 for product in PRODUCTS}
    fill_qty = {product: 0.0 for product in PRODUCTS}
    passive_fill_qty = {product: 0.0 for product in PRODUCTS}
    passive_rest_qty = {product: 0.0 for product in PRODUCTS}
    pair_proxy_shadow_qty = {product: 0.0 for product in PRODUCTS}
    pair_proxy_fill_qty = {product: 0.0 for product in PRODUCTS}
    hidden_expected_fill_qty = {product: 0.0 for product in PRODUCTS}
    hidden_expected_pnl = {product: 0.0 for product in PRODUCTS}
    max_abs_position = {product: 0 for product in PRODUCTS}
    end_position = {product: 0 for product in PRODUCTS}
    end_position_abs_sum = {product: 0 for product in PRODUCTS}
    end_position_day_count = {product: 0 for product in PRODUCTS}
    for result in results:
        for product in PRODUCTS:
            product_pnl[product] += result["product_pnl"].get(product, 0.0)
            product_max_drawdown[product] = max(
                product_max_drawdown[product], result.get("product_max_drawdown", {}).get(product, 0.0)
            )
            fill_qty[product] += result["stats"].get(f"{product}_fill_qty", 0.0)
            passive_fill_qty[product] += result["stats"].get(f"{product}_passive_fill_qty", 0.0)
            passive_rest_qty[product] += result["stats"].get(f"{product}_passive_rest_qty", 0.0)
            pair_proxy_shadow_qty[product] += result["stats"].get(f"{product}_pair_proxy_shadow_qty", 0.0)
            pair_proxy_fill_qty[product] += result["stats"].get(f"{product}_pair_proxy_fill_qty", 0.0)
            hidden_expected_fill_qty[product] += result["stats"].get(f"{product}_hidden_expected_fill_qty", 0.0)
            hidden_expected_pnl[product] += result["stats"].get(f"{product}_hidden_expected_pnl", 0.0)
            max_abs_position[product] = max(max_abs_position[product], result["max_abs_position"].get(product, 0))
            day_end_position = int(result.get("end_positions", {}).get(product, 0) or 0)
            end_position[product] += day_end_position
            end_position_abs_sum[product] += abs(day_end_position)
            if day_end_position:
                end_position_day_count[product] += 1
    return {
        "final_total_pnl": sum(result["final_total_pnl"] for result in results),
        "min_day_pnl": min((result["final_total_pnl"] for result in results), default=0.0),
        "max_day_drawdown": max((result["max_drawdown"] for result in results), default=0.0),
        "product_pnl": product_pnl,
        "product_max_drawdown": product_max_drawdown,
        "fill_qty": fill_qty,
        "passive_fill_ratio": {
            product: passive_fill_qty[product] / max(1.0, passive_rest_qty[product])
            for product in PRODUCTS
        },
        "pair_proxy_shadow_qty": pair_proxy_shadow_qty,
        "pair_proxy_fill_qty": pair_proxy_fill_qty,
        "hidden_expected_fill_qty": hidden_expected_fill_qty,
        "hidden_expected_pnl": hidden_expected_pnl,
        "hidden_4500_rank_score": hidden_expected_pnl.get("VEV_4500", 0.0),
        "max_abs_position": max_abs_position,
        "end_position": end_position,
        "end_position_abs_sum": end_position_abs_sum,
        "end_position_day_count": end_position_day_count,
        "limit_violations": sum(result["stats"].get("limit_violations", 0.0) for result in results),
        "max_trader_data_len": max((result.get("max_trader_data_len", result["trader_data_len"]) for result in results), default=0),
        "order_intent_summary": merge_intent_summaries(results),
        **combine_path_metrics(results),
    }


def main(
    *,
    default_round: int = 3,
    default_prices_root: Optional[Path] = None,
    default_days: Optional[List[int]] = None,
    default_output: Optional[Path] = None,
    default_market_trade_lag: int = 0,
    description: Optional[str] = None,
) -> None:
    args = parse_args(
        default_round=default_round,
        default_prices_root=default_prices_root,
        default_days=default_days,
        default_output=default_output,
        default_market_trade_lag=default_market_trade_lag,
        description=description,
    )
    if args.queue_share < 0.0 or args.queue_share > 1.0:
        raise ValueError("--queue-share must be between 0.0 and 1.0")
    if args.market_trade_lag < 0:
        raise ValueError("--market-trade-lag must be non-negative")
    if args.deep_pair_proxy_qty_ratio < 0.0 or args.deep_pair_proxy_qty_ratio > 1.5:
        raise ValueError("--deep-pair-proxy-qty-ratio must be between 0.0 and 1.5")
    if args.deep_pair_proxy_fill_prob < 0.0 or args.deep_pair_proxy_fill_prob > 1.0:
        raise ValueError("--deep-pair-proxy-fill-prob must be between 0.0 and 1.0")
    if args.deep_pair_proxy_confidence < 0.0 or args.deep_pair_proxy_confidence > 1.0:
        raise ValueError("--deep-pair-proxy-confidence must be between 0.0 and 1.0")
    module = load_trader_module(args.candidate)
    apply_variant(module, args.variant)
    hidden_4500_prior = load_hidden_4500_prior(args.hidden_4500_prior)
    results = [
        replay_day(
            module.Trader,
            args.prices_root,
            day,
            args.passive,
            args.queue_share,
            args.timestamp_max,
            args.round_number,
            args.market_trade_lag,
            args.deep_pair_proxy_fills,
            args.deep_pair_proxy_qty_ratio,
            args.deep_pair_proxy_fill_prob,
            args.deep_pair_proxy_confidence,
            hidden_4500_prior,
        )
        for day in args.days
    ]
    payload = {
        "candidate": str(args.candidate),
        "candidate_source_identity": candidate_source_identity(args.candidate),
        "round": args.round_number,
        "variant": args.variant,
        "passive": args.passive,
        "queue_share": args.queue_share,
        "timestamp_max": args.timestamp_max,
        "market_trade_lag": args.market_trade_lag,
        "deep_pair_proxy_fills": args.deep_pair_proxy_fills,
        "deep_pair_proxy_qty_ratio": args.deep_pair_proxy_qty_ratio,
        "deep_pair_proxy_fill_prob": args.deep_pair_proxy_fill_prob,
        "deep_pair_proxy_confidence": args.deep_pair_proxy_confidence,
        "hidden_4500_prior": str(args.hidden_4500_prior) if args.hidden_4500_prior else None,
        "days": args.days,
        "aggregate": aggregate(results),
        "day_results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if not args.quiet:
        print(json.dumps(payload["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
