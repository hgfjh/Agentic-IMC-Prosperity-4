from __future__ import annotations

import argparse
import csv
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


PRODUCTS = (
    "GALAXY_SOUNDS_DARK_MATTER",
    "GALAXY_SOUNDS_BLACK_HOLES",
    "GALAXY_SOUNDS_PLANETARY_RINGS",
    "GALAXY_SOUNDS_SOLAR_WINDS",
    "GALAXY_SOUNDS_SOLAR_FLAMES",
    "SLEEP_POD_SUEDE",
    "SLEEP_POD_LAMB_WOOL",
    "SLEEP_POD_POLYESTER",
    "SLEEP_POD_NYLON",
    "SLEEP_POD_COTTON",
    "MICROCHIP_CIRCLE",
    "MICROCHIP_OVAL",
    "MICROCHIP_SQUARE",
    "MICROCHIP_RECTANGLE",
    "MICROCHIP_TRIANGLE",
    "PEBBLES_XS",
    "PEBBLES_S",
    "PEBBLES_M",
    "PEBBLES_L",
    "PEBBLES_XL",
    "ROBOT_VACUUMING",
    "ROBOT_MOPPING",
    "ROBOT_DISHES",
    "ROBOT_LAUNDRY",
    "ROBOT_IRONING",
    "UV_VISOR_YELLOW",
    "UV_VISOR_AMBER",
    "UV_VISOR_ORANGE",
    "UV_VISOR_RED",
    "UV_VISOR_MAGENTA",
    "TRANSLATOR_SPACE_GRAY",
    "TRANSLATOR_ASTRO_BLACK",
    "TRANSLATOR_ECLIPSE_CHARCOAL",
    "TRANSLATOR_GRAPHITE_MIST",
    "TRANSLATOR_VOID_BLUE",
    "PANEL_1X2",
    "PANEL_2X2",
    "PANEL_1X4",
    "PANEL_2X4",
    "PANEL_4X4",
    "OXYGEN_SHAKE_MORNING_BREATH",
    "OXYGEN_SHAKE_EVENING_BREATH",
    "OXYGEN_SHAKE_MINT",
    "OXYGEN_SHAKE_CHOCOLATE",
    "OXYGEN_SHAKE_GARLIC",
    "SNACKPACK_CHOCOLATE",
    "SNACKPACK_VANILLA",
    "SNACKPACK_PISTACHIO",
    "SNACKPACK_STRAWBERRY",
    "SNACKPACK_RASPBERRY",
)
PRODUCT_SET = set(PRODUCTS)
LIMITS = {product: 10 for product in PRODUCTS}


def pnl_path_metrics(pnl_path: List[float]) -> Dict[str, float]:
    returns = [pnl_path[index] - pnl_path[index - 1] for index in range(1, len(pnl_path))]
    if not returns:
        return {
            "pnl_return_count": 0,
            "pnl_return_sum": 0.0,
            "pnl_return_square_sum": 0.0,
            "pnl_downside_count": 0,
            "pnl_downside_square_sum": 0.0,
            "sharpe_proxy": 0.0,
            "sortino_proxy": 0.0,
        }
    mean_return = sum(returns) / len(returns)
    variance = sum((value - mean_return) ** 2 for value in returns) / max(1, len(returns) - 1)
    downside_values = [value for value in returns if value < 0.0]
    downside = math.sqrt(sum(value * value for value in downside_values) / len(downside_values)) if downside_values else 0.0
    stdev = math.sqrt(variance)
    return {
        "pnl_return_count": len(returns),
        "pnl_return_sum": sum(returns),
        "pnl_return_square_sum": sum(value * value for value in returns),
        "pnl_downside_count": len(downside_values),
        "pnl_downside_square_sum": sum(value * value for value in downside_values),
        "sharpe_proxy": mean_return / stdev if stdev > 0.0 else 0.0,
        "sortino_proxy": mean_return / downside if downside > 0.0 else 0.0,
    }


def combine_path_metrics(results: List[Dict[str, Any]]) -> Dict[str, float]:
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


def _float_stat(stats: Dict[str, Any], key: str) -> float:
    value = stats.get(key, 0.0)
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def order_intent_summary_from_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compact simulated intent/fill denominators; official denominators remain unproven."""
    by_product: Dict[str, Dict[str, Any]] = {}
    by_likelihood: Dict[str, Dict[str, Any]] = {
        "submitted_total": {
            "orders": 0,
            "submitted_qty": 0.0,
            "replay_filled_qty": 0.0,
            "official_denominator_proven": False,
        },
        "simulated_marketable": {
            "orders": 0,
            "submitted_qty": 0.0,
            "replay_filled_qty": 0.0,
            "official_denominator_proven": False,
        },
        "simulated_passive_qshare": {
            "orders": 0,
            "submitted_qty": 0.0,
            "replay_filled_qty": 0.0,
            "official_denominator_proven": False,
        },
    }
    totals = {
        "orders": 0,
        "submitted_qty": 0.0,
        "replay_filled_qty": 0.0,
        "simulated_marketable_qty": 0.0,
        "simulated_passive_submitted_qty": 0.0,
        "simulated_passive_filled_qty": 0.0,
    }

    for product in PRODUCTS:
        orders = int(_float_stat(stats, f"{product}_order_count"))
        submitted_qty = _float_stat(stats, f"{product}_submitted_qty")
        taker_qty = _float_stat(stats, f"{product}_taker_qty")
        passive_submitted_qty = _float_stat(stats, f"{product}_passive_rest_qty")
        passive_filled_qty = _float_stat(stats, f"{product}_passive_fill_qty")
        replay_filled_qty = _float_stat(stats, f"{product}_fill_qty")
        fill_count = int(_float_stat(stats, f"{product}_fill_count"))

        if not any((orders, submitted_qty, taker_qty, passive_submitted_qty, passive_filled_qty, replay_filled_qty)):
            continue

        by_product[product] = {
            "orders": orders,
            "submitted_qty": submitted_qty,
            "replay_filled_qty": replay_filled_qty,
            "fill_count": fill_count,
            "simulated_marketable_qty": taker_qty,
            "simulated_passive_submitted_qty": passive_submitted_qty,
            "simulated_passive_filled_qty": passive_filled_qty,
            "official_submitted_qty": 0.0,
            "official_filled_qty": 0.0,
            "official_denominator_proven": False,
        }

        totals["orders"] += orders
        totals["submitted_qty"] += submitted_qty
        totals["replay_filled_qty"] += replay_filled_qty
        totals["simulated_marketable_qty"] += taker_qty
        totals["simulated_passive_submitted_qty"] += passive_submitted_qty
        totals["simulated_passive_filled_qty"] += passive_filled_qty

        by_likelihood["submitted_total"]["orders"] += orders
        by_likelihood["submitted_total"]["submitted_qty"] += submitted_qty
        by_likelihood["submitted_total"]["replay_filled_qty"] += replay_filled_qty
        by_likelihood["simulated_marketable"]["submitted_qty"] += taker_qty
        by_likelihood["simulated_marketable"]["replay_filled_qty"] += taker_qty
        by_likelihood["simulated_passive_qshare"]["submitted_qty"] += passive_submitted_qty
        by_likelihood["simulated_passive_qshare"]["replay_filled_qty"] += passive_filled_qty

    for bucket in by_likelihood.values():
        submitted_qty = float(bucket.get("submitted_qty", 0.0) or 0.0)
        bucket["replay_fill_ratio"] = (
            float(bucket.get("replay_filled_qty", 0.0) or 0.0) / submitted_qty if submitted_qty else 0.0
        )

    return {
        "calibration_source": "round5_replay_simulation",
        "official_denominator_available": False,
        "official_denominator_reason": (
            "ROUND_5 official logs do not expose a submitted-order denominator tape; "
            "hidden queue posterior calibration must use only proven official denominators."
        ),
        "proven_denominators": {
            "available": False,
            "submitted_qty": 0.0,
            "filled_qty": 0.0,
            "by_product": {},
            "by_likelihood": {},
        },
        "passive_proof_blocker": {
            "promotion_blocker": True,
            "blocker": "round5_official_fill_posterior_unavailable",
            "reason": "Official submitted-order denominators are unavailable for ROUND_5 passive proof.",
        },
        "totals": totals,
        "by_product": by_product,
        "by_likelihood": by_likelihood,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Round 5 generic replay and attribution harness.")
    parser.add_argument("--candidate", type=Path, default=ROOT / "algorithm.py")
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_5")
    parser.add_argument("--round", dest="round_number", type=int, default=5, choices=[5])
    parser.add_argument("--days", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--passive", action="store_true")
    parser.add_argument("--queue-share", type=float, default=0.25)
    parser.add_argument("--timestamp-max", type=int, default=None)
    parser.add_argument("--market-trade-lag", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "tasks" / "generated" / "round5_replay.json")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def load_trader_module(path: Path):
    spec = importlib.util.spec_from_file_location("round5_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


def load_prices(path: Path) -> Dict[int, Dict[str, Dict[str, str]]]:
    grouped: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            grouped[int(float(row["timestamp"]))][row["product"]] = row
    return dict(sorted(grouped.items()))


def validate_loaded_products(prices: Dict[int, Dict[str, Dict[str, str]]], day: int) -> None:
    discovered = {product for rows in prices.values() for product in rows}
    extra = sorted(discovered - PRODUCT_SET)
    missing = sorted(PRODUCT_SET - discovered)
    if extra or missing:
        raise ValueError(f"Round 5 day {day} product mismatch: extra={extra}, missing={missing}")


def load_trades(path: Path) -> Dict[int, Dict[str, List[Trade]]]:
    grouped: Dict[int, Dict[str, List[Trade]]] = defaultdict(lambda: defaultdict(list))
    if not path.exists():
        return grouped
    with path.open(newline="") as handle:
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
            remaining = int(order.quantity)
            updated_sells: List[Tuple[int, int]] = []
            for price, signed_volume in sell_levels:
                available = -int(signed_volume)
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
                resting.append(Order(product, int(order.price), remaining))
        elif order.quantity < 0:
            remaining = int(-order.quantity)
            updated_buys: List[Tuple[int, int]] = []
            for price, available in buy_levels:
                available = int(available)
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
                resting.append(Order(product, int(order.price), -remaining))
    return fills, resting, taker_qty


def infer_passive_volume(trades: Iterable[Trade], side: str, price: int) -> int:
    volume = 0
    for trade in trades:
        quantity = abs(int(trade.quantity))
        if side == "buy" and trade.price <= price:
            volume += quantity
        elif side == "sell" and trade.price >= price:
            volume += quantity
    return volume


def simulate_passive(
    product: str,
    resting: List[Order],
    next_trades: Iterable[Trade],
    timestamp: int,
    queue_share: float,
) -> Tuple[List[Trade], int]:
    fills: List[Trade] = []
    total_qty = 0
    queue_share = max(0.0, min(1.0, float(queue_share)))
    for order in resting:
        side = "buy" if order.quantity > 0 else "sell"
        visible_volume = infer_passive_volume(next_trades, side, int(order.price))
        fill_qty = min(abs(int(order.quantity)), int(math.floor(visible_volume * queue_share)))
        if fill_qty <= 0:
            continue
        if side == "buy":
            fills.append(Trade(product, int(order.price), fill_qty, buyer="SUBMISSION", seller="BOT", timestamp=timestamp + 100))
        else:
            fills.append(Trade(product, int(order.price), fill_qty, buyer="BOT", seller="SUBMISSION", timestamp=timestamp + 100))
        total_qty += fill_qty
    return fills, total_qty


def apply_fills(positions: Dict[str, int], cash: Dict[str, float], fills: List[Trade]) -> None:
    for fill in fills:
        quantity = abs(int(fill.quantity))
        if fill.buyer == "SUBMISSION":
            positions[fill.symbol] += quantity
            cash[fill.symbol] -= fill.price * quantity
        elif fill.seller == "SUBMISSION":
            positions[fill.symbol] -= quantity
            cash[fill.symbol] += fill.price * quantity


def replay_day(
    trader_cls,
    prices_root: Path,
    day: int,
    passive: bool,
    queue_share: float,
    timestamp_max: Optional[int],
    market_trade_lag: int,
) -> Dict[str, Any]:
    if market_trade_lag < 0:
        raise ValueError("market_trade_lag must be non-negative")
    prices = load_prices(prices_root / f"prices_round_5_day_{day}.csv")
    validate_loaded_products(prices, day)
    trades = load_trades(prices_root / f"trades_round_5_day_{day}.csv")
    timestamps = [timestamp for timestamp in prices if timestamp_max is None or timestamp <= timestamp_max]
    if not timestamps:
        raise ValueError(f"No timestamps selected for day {day} with timestamp_max={timestamp_max}")
    trader = trader_cls()
    trader_data = ""
    positions = {product: 0 for product in PRODUCTS}
    cash = {product: 0.0 for product in PRODUCTS}
    own_trades = {product: [] for product in PRODUCTS}
    pnl_path: List[float] = []
    product_pnl_path: List[Dict[str, float]] = []
    max_abs_position = {product: 0 for product in PRODUCTS}
    stats = defaultdict(float)
    max_trader_data_len = 0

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
        next_trades = trades[timestamps[index + 1]] if index + 1 < len(timestamps) else defaultdict(list)
        next_own_trades = {product: [] for product in PRODUCTS}
        for product in PRODUCTS:
            raw_orders = orders_by_product.get(product, []) if isinstance(orders_by_product, dict) else []
            orders = [order for order in raw_orders if isinstance(order, Order)]
            stats[f"{product}_order_count"] += len(orders)
            stats[f"{product}_submitted_qty"] += sum(abs(order.quantity) for order in orders)
            ok, reason = validate_product_orders(product, positions[product], orders)
            if not ok:
                stats["limit_violations"] += 1
                stats[f"{product}_{reason}"] += 1
                continue
            depth = copy_depth(order_depths.get(product, OrderDepth()))
            immediate_fills, resting, taker_qty = simulate_immediate(product, orders, depth, timestamp)
            passive_fills: List[Trade] = []
            passive_qty = 0
            if passive:
                passive_fills, passive_qty = simulate_passive(product, resting, next_trades.get(product, []), timestamp, queue_share)
            all_fills = immediate_fills + passive_fills
            apply_fills(positions, cash, all_fills)
            next_own_trades[product] = all_fills
            stats[f"{product}_taker_qty"] += taker_qty
            stats[f"{product}_passive_rest_qty"] += sum(abs(order.quantity) for order in resting)
            stats[f"{product}_passive_fill_qty"] += passive_qty
            stats[f"{product}_fill_count"] += len(all_fills)
            stats[f"{product}_fill_qty"] += sum(abs(fill.quantity) for fill in all_fills)
            max_abs_position[product] = max(max_abs_position[product], abs(positions[product]))
        own_trades = next_own_trades
        current_mids = mids(rows)
        product_pnl = {product: cash[product] + positions[product] * current_mids.get(product, 0.0) for product in PRODUCTS}
        product_pnl_path.append(product_pnl)
        pnl_path.append(sum(product_pnl.values()))

    final_mids = mids(prices[timestamps[-1]])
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
    path_metrics = pnl_path_metrics(pnl_path)
    return {
        "day": day,
        "round": 5,
        "market_trade_lag": market_trade_lag,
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
        "stats": dict(stats),
        "trader_data_len": len(trader_data),
        "final_trader_data_len": len(trader_data),
        "max_trader_data_len": max_trader_data_len,
        **path_metrics,
    }


def aggregate(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    product_pnl = {product: 0.0 for product in PRODUCTS}
    product_max_drawdown = {product: 0.0 for product in PRODUCTS}
    fill_qty = {product: 0.0 for product in PRODUCTS}
    passive_fill_qty = {product: 0.0 for product in PRODUCTS}
    passive_rest_qty = {product: 0.0 for product in PRODUCTS}
    max_abs_position = {product: 0 for product in PRODUCTS}
    end_position = {product: 0 for product in PRODUCTS}
    end_position_abs_sum = {product: 0 for product in PRODUCTS}
    end_position_day_count = {product: 0 for product in PRODUCTS}
    combined_stats: Dict[str, float] = defaultdict(float)
    for result in results:
        stats = result.get("stats", {})
        for key, value in stats.items():
            try:
                combined_stats[key] += float(value or 0.0)
            except (TypeError, ValueError):
                continue
        for product in PRODUCTS:
            product_pnl[product] += result.get("product_pnl", {}).get(product, 0.0)
            product_max_drawdown[product] = max(product_max_drawdown[product], result.get("product_max_drawdown", {}).get(product, 0.0))
            fill_qty[product] += stats.get(f"{product}_fill_qty", 0.0)
            passive_fill_qty[product] += stats.get(f"{product}_passive_fill_qty", 0.0)
            passive_rest_qty[product] += stats.get(f"{product}_passive_rest_qty", 0.0)
            max_abs_position[product] = max(max_abs_position[product], result.get("max_abs_position", {}).get(product, 0))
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
        "max_abs_position": max_abs_position,
        "end_position": end_position,
        "end_position_abs_sum": end_position_abs_sum,
        "end_position_day_count": end_position_day_count,
        "limit_violations": sum(result["stats"].get("limit_violations", 0.0) for result in results),
        "max_trader_data_len": max((result.get("max_trader_data_len", result["trader_data_len"]) for result in results), default=0),
        "order_intent_summary": order_intent_summary_from_stats(combined_stats),
        **combine_path_metrics(results),
    }


def main() -> None:
    args = parse_args()
    module = load_trader_module(args.candidate)
    trader_cls = getattr(module, "Trader")
    results = [
        replay_day(
            trader_cls,
            args.prices_root,
            day,
            passive=bool(args.passive),
            queue_share=float(args.queue_share),
            timestamp_max=args.timestamp_max,
            market_trade_lag=int(args.market_trade_lag),
        )
        for day in args.days
    ]
    payload = {
        "candidate": str(args.candidate),
        "prices_root": str(args.prices_root),
        "round": 5,
        "days": list(args.days),
        "passive": bool(args.passive),
        "queue_share": float(args.queue_share),
        "timestamp_max": args.timestamp_max,
        "market_trade_lag": int(args.market_trade_lag),
        "results": results,
        "aggregate": aggregate(results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if not args.quiet:
        print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
