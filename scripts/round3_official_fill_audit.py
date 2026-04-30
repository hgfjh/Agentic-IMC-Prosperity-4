import argparse
import csv
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Listing, Observation, Order, OrderDepth, Trade, TradingState


PRODUCTS = [
    "HYDROGEL_PACK",
    "VELVETFRUIT_EXTRACT",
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
]


def load_trader_module(path: Path):
    spec = importlib.util.spec_from_file_location("round3_official_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load candidate module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def parse_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    return float(value)


def parse_int(value: Any) -> Optional[int]:
    parsed = parse_float(value)
    if parsed is None:
        return None
    return int(parsed)


def load_official_payload(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text())
    if "tradeHistory" not in payload and path.suffix == ".json":
        log_path = path.with_suffix(".log")
        if log_path.exists():
            payload = json.loads(log_path.read_text())
    return payload


def parse_activities(payload: Dict[str, Any]) -> Tuple[List[int], Dict[int, Dict[str, Dict[str, str]]]]:
    activities = str(payload.get("activitiesLog") or "")
    reader = csv.DictReader(activities.splitlines(), delimiter=";")
    rows_by_ts: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
    for row in reader:
        if not row or not row.get("timestamp") or not row.get("product"):
            continue
        timestamp = int(row["timestamp"])
        rows_by_ts[timestamp][row["product"]] = row
    timestamps = sorted(rows_by_ts)
    return timestamps, rows_by_ts


def build_depth(row: Dict[str, str]) -> OrderDepth:
    depth = OrderDepth()
    for idx in range(1, 4):
        bid_price = parse_int(row.get(f"bid_price_{idx}"))
        bid_volume = parse_int(row.get(f"bid_volume_{idx}"))
        if bid_price is not None and bid_volume is not None:
            depth.buy_orders[bid_price] = bid_volume
        ask_price = parse_int(row.get(f"ask_price_{idx}"))
        ask_volume = parse_int(row.get(f"ask_volume_{idx}"))
        if ask_price is not None and ask_volume is not None:
            depth.sell_orders[ask_price] = -abs(ask_volume)
    return depth


def best_bid_ask(row: Dict[str, str]) -> Tuple[Optional[int], Optional[int]]:
    return parse_int(row.get("bid_price_1")), parse_int(row.get("ask_price_1"))


def parse_trade(item: Dict[str, Any]) -> Trade:
    return Trade(
        symbol=str(item.get("symbol") or ""),
        price=int(float(item.get("price") or 0)),
        quantity=int(abs(float(item.get("quantity") or 0))),
        buyer=str(item.get("buyer") or ""),
        seller=str(item.get("seller") or ""),
        timestamp=int(float(item.get("timestamp") or 0)),
    )


def split_trades(payload: Dict[str, Any]) -> Tuple[Dict[int, Dict[str, List[Trade]]], Dict[int, Dict[str, List[Trade]]]]:
    public_by_ts: Dict[int, Dict[str, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    own_by_ts: Dict[int, Dict[str, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    for item in payload.get("tradeHistory") or []:
        trade = parse_trade(item)
        if trade.buyer == "SUBMISSION" or trade.seller == "SUBMISSION":
            own_by_ts[trade.timestamp][trade.symbol].append(trade)
        else:
            public_by_ts[trade.timestamp][trade.symbol].append(trade)
    return public_by_ts, own_by_ts


def fill_side(trade: Trade) -> str:
    if trade.buyer == "SUBMISSION":
        return "BUY"
    if trade.seller == "SUBMISSION":
        return "SELL"
    return ""


def fill_counterparty(trade: Trade) -> str:
    if trade.buyer == "SUBMISSION":
        return str(trade.seller or "")
    if trade.seller == "SUBMISSION":
        return str(trade.buyer or "")
    return ""


def time_bucket(timestamp: int) -> str:
    progress = timestamp / 100000.0
    if progress < 0.33:
        return "early"
    if progress < 0.75:
        return "mid"
    return "late"


def compatible_fill_price(side: str, order_price: int, fill_price: int) -> bool:
    if side == "BUY":
        return fill_price <= order_price
    if side == "SELL":
        return fill_price >= order_price
    return False


def take_compatible_fill_qty(
    fill_remaining: Dict[Tuple[int, str, str, int, str], int],
    timestamp: int,
    product: str,
    side: str,
    order_price: int,
    quantity: int,
) -> Tuple[int, Dict[str, int]]:
    matched = 0
    counterparties: Dict[str, int] = defaultdict(int)
    keys = [
        key
        for key, available in fill_remaining.items()
        if available > 0 and key[0] == timestamp and key[1] == product and key[2] == side and compatible_fill_price(side, order_price, key[3])
    ]
    keys.sort(key=lambda key: key[3], reverse=(side == "SELL"))
    for key in keys:
        if matched >= quantity:
            break
        used = min(quantity - matched, fill_remaining[key])
        fill_remaining[key] -= used
        matched += used
        counterparties[str(key[4] or "UNKNOWN")] += used
    return matched, dict(sorted(counterparties.items()))


def has_compatible_order(order_keys_seen: Iterable[Tuple[int, str, str, int]], timestamp: int, product: str, side: str, fill_price: int) -> bool:
    return any(
        seen_ts == timestamp
        and seen_product == product
        and seen_side == side
        and compatible_fill_price(side, seen_price, fill_price)
        for seen_ts, seen_product, seen_side, seen_price in order_keys_seen
    )


def market_volume_at_or_through(trades: Iterable[Trade], side: str, price: int) -> int:
    volume = 0
    for trade in trades:
        qty = abs(trade.quantity)
        if side == "BUY" and trade.price <= price:
            volume += qty
        elif side == "SELL" and trade.price >= price:
            volume += qty
    return volume


def classify_order(order: Order, bid: Optional[int], ask: Optional[int]) -> str:
    if order.quantity > 0:
        if ask is not None and order.price >= ask:
            return "cross_or_marketable_buy"
        if bid is not None and order.price == bid:
            return "at_best_bid"
        if bid is not None and ask is not None and bid < order.price < ask:
            return "inside_bid"
        if bid is not None and order.price < bid:
            return "below_best_bid"
        return "buy_other"
    if bid is not None and order.price <= bid:
        return "cross_or_marketable_sell"
    if ask is not None and order.price == ask:
        return "at_best_ask"
    if bid is not None and ask is not None and bid < order.price < ask:
        return "inside_ask"
    if ask is not None and order.price > ask:
        return "above_best_ask"
    return "sell_other"


def queue_ahead(order: Order, depth: OrderDepth) -> int:
    if order.quantity > 0:
        return max(0, depth.buy_orders.get(order.price, 0))
    return max(0, -depth.sell_orders.get(order.price, 0))


def update_positions(positions: Dict[str, int], fills: Iterable[Trade]) -> None:
    for fill in fills:
        qty = abs(fill.quantity)
        if fill.buyer == "SUBMISSION":
            positions[fill.symbol] = positions.get(fill.symbol, 0) + qty
        elif fill.seller == "SUBMISSION":
            positions[fill.symbol] = positions.get(fill.symbol, 0) - qty


def summarize(rows: List[Dict[str, Any]], unmatched_fills: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_product: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"orders": 0, "submitted_qty": 0, "filled_qty": 0})
    by_product_side: Dict[str, Dict[str, Any]] = defaultdict(lambda: defaultdict(lambda: {"orders": 0, "submitted_qty": 0, "filled_qty": 0}))
    by_relation: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"orders": 0, "submitted_qty": 0, "filled_qty": 0})
    by_product_relation: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"orders": 0, "submitted_qty": 0, "filled_qty": 0})
    )
    posterior: Dict[Tuple[str, str, str, str], Dict[str, Any]] = defaultdict(
        lambda: {"orders": 0, "submitted_qty": 0, "filled_qty": 0, "counterparties": defaultdict(int)}
    )
    for row in rows:
        qty = int(row["quantity_abs"])
        filled = int(row["official_filled_qty"])
        for bucket in (by_product[row["product"]], by_relation[row["relation"]], by_product_relation[row["product"]][row["relation"]]):
            bucket["orders"] += 1
            bucket["submitted_qty"] += qty
            bucket["filled_qty"] += filled
        side_bucket = by_product_side[row["product"]][row["side"]]
        side_bucket["orders"] += 1
        side_bucket["submitted_qty"] += qty
        side_bucket["filled_qty"] += filled
        key = (row["product"], row["side"], row["relation"], row["time_bucket"])
        posterior_bucket = posterior[key]
        posterior_bucket["orders"] += 1
        posterior_bucket["submitted_qty"] += qty
        posterior_bucket["filled_qty"] += filled
        for counterparty, counterparty_qty in row.get("official_counterparties", {}).items():
            posterior_bucket["counterparties"][counterparty] += int(counterparty_qty)

    def add_rates(bucket: Dict[str, Any]) -> Dict[str, Any]:
        for value in bucket.values():
            if isinstance(value, dict) and "submitted_qty" in value:
                submitted = float(value.get("submitted_qty") or 0)
                value["fill_rate"] = (float(value.get("filled_qty") or 0) / submitted) if submitted else 0.0
                add_rates(value)
        return bucket

    posterior_rows = []
    for (product, side, relation, bucket_name), bucket in sorted(posterior.items()):
        submitted = float(bucket.get("submitted_qty") or 0.0)
        filled = float(bucket.get("filled_qty") or 0.0)
        posterior_rows.append(
            {
                "key": "|".join((product, side, relation, bucket_name)),
                "product": product,
                "side": side,
                "relation": relation,
                "time_bucket": bucket_name,
                "orders": int(bucket.get("orders") or 0),
                "submitted_qty": int(bucket.get("submitted_qty") or 0),
                "filled_qty": int(bucket.get("filled_qty") or 0),
                "fill_rate": (filled / submitted) if submitted else 0.0,
                "counterparties": dict(sorted(bucket["counterparties"].items())),
            }
        )

    return {
        "submitted_order_source": "sidecar_rerun",
        "fill_match_policy": "same_timestamp_price_compatible",
        "total_orders": len(rows),
        "submitted_qty": sum(int(row["quantity_abs"]) for row in rows),
        "official_filled_qty": sum(int(row["official_filled_qty"]) for row in rows),
        "fill_rate": (
            sum(int(row["official_filled_qty"]) for row in rows) / sum(int(row["quantity_abs"]) for row in rows)
            if rows
            else 0.0
        ),
        "by_product": add_rates(dict(sorted(by_product.items()))),
        "by_product_side": add_rates({product: dict(sides) for product, sides in sorted(by_product_side.items())}),
        "by_relation": add_rates(dict(sorted(by_relation.items()))),
        "by_product_relation": add_rates({product: dict(relations) for product, relations in sorted(by_product_relation.items())}),
        "posterior_key_kind": "product_side_relation_time_v1",
        "posterior_rows": posterior_rows,
        "submitted_vs_filled": {
            "key_kind": "product_side_relation_time_v1",
            "rows": posterior_rows,
        },
        "unmatched_official_fills": unmatched_fills,
    }


def run_audit(
    log_path: Path,
    sidecar_path: Path,
    *,
    round_number: int = 3,
    market_trade_lag: Optional[int] = None,
) -> Dict[str, Any]:
    payload = load_official_payload(log_path)
    module = load_trader_module(sidecar_path)
    trader = module.Trader()
    timestamps, rows_by_ts = parse_activities(payload)
    public_by_ts, own_by_ts = split_trades(payload)
    lag = int(1 if market_trade_lag is None and int(round_number) == 4 else (market_trade_lag or 0))
    positions = {product: 0 for product in PRODUCTS}
    trader_data = ""
    previous_own_trades = {product: [] for product in PRODUCTS}
    audit_rows: List[Dict[str, Any]] = []
    order_keys_seen = set()

    fill_remaining: Dict[Tuple[int, str, str, int, str], int] = defaultdict(int)
    for timestamp, by_product in own_by_ts.items():
        for product, fills in by_product.items():
            for fill in fills:
                side = fill_side(fill)
                if side:
                    fill_remaining[(timestamp, product, side, int(fill.price), fill_counterparty(fill))] += abs(fill.quantity)

    for index, timestamp in enumerate(timestamps):
        rows = rows_by_ts[timestamp]
        order_depths = {product: build_depth(row) for product, row in rows.items()}
        market_trade_index = index - lag
        market_trade_timestamp = timestamps[market_trade_index] if market_trade_index >= 0 else None
        market_trade_rows = public_by_ts.get(market_trade_timestamp, {}) if market_trade_timestamp is not None else {}
        market_trades = {product: market_trade_rows.get(product, []) for product in PRODUCTS}
        state = TradingState(
            traderData=trader_data,
            timestamp=timestamp,
            listings={product: Listing(product, product, "XIRECS") for product in rows},
            order_depths=order_depths,
            own_trades=previous_own_trades,
            market_trades=market_trades,
            position=dict(positions),
            observations=Observation({}, {}),
        )
        orders_by_product, _, trader_data = trader.run(state)
        next_timestamp = timestamps[index + 1] if index + 1 < len(timestamps) else None
        for product, orders in orders_by_product.items():
            row = rows.get(product)
            if row is None:
                continue
            bid, ask = best_bid_ask(row)
            depth = order_depths[product]
            for order_index, order in enumerate(orders):
                side = "BUY" if order.quantity > 0 else "SELL"
                qty = abs(int(order.quantity))
                key = (timestamp, product, side, int(order.price))
                matched_qty, matched_counterparties = take_compatible_fill_qty(fill_remaining, timestamp, product, side, int(order.price), qty)
                order_keys_seen.add(key)
                same_public = market_volume_at_or_through(public_by_ts.get(timestamp, {}).get(product, []), side, int(order.price))
                lagged_public = (
                    market_volume_at_or_through(public_by_ts.get(market_trade_timestamp, {}).get(product, []), side, int(order.price))
                    if market_trade_timestamp is not None
                    else 0
                )
                next_public = (
                    market_volume_at_or_through(public_by_ts.get(next_timestamp, {}).get(product, []), side, int(order.price))
                    if next_timestamp is not None
                    else 0
                )
                audit_rows.append(
                    {
                        "timestamp": timestamp,
                        "product": product,
                        "order_index": order_index,
                        "side": side,
                        "price": int(order.price),
                        "quantity_abs": qty,
                        "time_bucket": time_bucket(timestamp),
                        "position_before": int(positions.get(product, 0)),
                        "best_bid": bid,
                        "best_ask": ask,
                        "relation": classify_order(order, bid, ask),
                        "queue_ahead_at_price": queue_ahead(order, depth),
                        "market_trade_lag": lag,
                        "market_trade_source_timestamp": market_trade_timestamp,
                        "public_volume_same_ts_at_or_through": same_public,
                        "public_volume_lagged_ts_at_or_through": lagged_public,
                        "public_volume_next_ts_at_or_through": next_public,
                        "official_filled_qty": matched_qty,
                        "official_counterparties": matched_counterparties,
                    }
                )
        current_fills = own_by_ts.get(timestamp, {})
        update_positions(positions, [fill for fills in current_fills.values() for fill in fills])
        previous_own_trades = {product: current_fills.get(product, []) for product in PRODUCTS}

    unmatched_fills = []
    for (timestamp, product, side, price, counterparty), qty in sorted(fill_remaining.items()):
        if qty <= 0:
            continue
        prev_key = (timestamp - 100, product, side, price)
        unmatched_fills.append(
            {
                "timestamp": timestamp,
                "product": product,
                "side": side,
                "price": price,
                "counterparty": counterparty,
                "quantity_abs": qty,
                "matching_order_same_ts": has_compatible_order(order_keys_seen, timestamp, product, side, price),
                "matching_order_prev_100": has_compatible_order(order_keys_seen, timestamp - 100, product, side, price),
            }
        )

    return {
        "log_path": str(log_path),
        "sidecar_path": str(sidecar_path),
        "run_id": log_path.stem,
        "round": int(round_number),
        "market_trade_lag": lag,
        "profit": payload.get("profit"),
        "summary": summarize(audit_rows, unmatched_fills),
        "orders": audit_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit official fills against reconstructed submitted orders.")
    parser.add_argument("--log", required=True, type=Path, help="Official .log or .json file")
    parser.add_argument("--sidecar", type=Path, help="Submitted .py sidecar. Defaults to log stem .py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--round", dest="round_number", type=int, default=3)
    parser.add_argument("--market-trade-lag", type=int, default=None)
    parser.add_argument("--compact", action="store_true", help="Write summary only")
    args = parser.parse_args()

    sidecar = args.sidecar or args.log.with_suffix(".py")
    result = run_audit(args.log, sidecar, round_number=args.round_number, market_trade_lag=args.market_trade_lag)
    if args.compact:
        result.pop("orders", None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result["summary"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
