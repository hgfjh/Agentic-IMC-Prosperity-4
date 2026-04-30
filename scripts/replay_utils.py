import csv
import importlib.util
import random
import re
import sys
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Order, OrderDepth, Trade

ASH_COATED_OSMIUM = "ASH_COATED_OSMIUM"
INTARIAN_PEPPER_ROOT = "INTARIAN_PEPPER_ROOT"
PRODUCTS = [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM]

PATH_PROFILES = {
    "iid": {
        "sticky_prob": 0.0,
        "side_drop_prob": 0.0,
        "insert_prob": 0.0,
        "spread_scales": {
            "tight": 1.0,
            "normal": 1.0,
            "wide": 1.0,
            "one_sided": 1.0,
        },
    },
    "sticky": {
        "sticky_prob": 0.55,
        "side_drop_prob": 0.0,
        "insert_prob": 0.0,
        "repair_prob": 1.0,
        "repair_level_threshold": 1,
        "repair_volume_scale": 0.50,
        "spread_scales": {
            "tight": 1.0,
            "normal": 1.0,
            "wide": 1.0,
            "one_sided": 1.0,
        },
    },
    "sticky_harsh": {
        "sticky_prob": 0.70,
        "side_drop_prob": 0.0,
        "insert_prob": 0.0,
        "spread_scales": {
            "tight": 1.0,
            "normal": 1.0,
            "wide": 1.0,
            "one_sided": 1.0,
        },
    },
    "insert_lite": {
        "sticky_prob": 0.35,
        "side_drop_prob": 0.0,
        "insert_prob": 0.18,
        "repair_prob": 0.0,
        "repair_level_threshold": -1,
        "repair_volume_scale": 0.50,
        "spread_scales": {
            "tight": 0.95,
            "normal": 1.0,
            "wide": 1.05,
            "one_sided": 1.0,
        },
    },
    "restore_masked": {
        "sticky_prob": 0.35,
        "side_drop_prob": 0.0,
        "insert_prob": 0.0,
        "repair_prob": 1.0,
        "repair_level_threshold": 1,
        "repair_volume_scale": 0.50,
        "spread_scales": {
            "tight": 1.0,
            "normal": 1.0,
            "wide": 1.0,
            "one_sided": 1.0,
        },
    },
    "side_shock": {
        "sticky_prob": 0.25,
        "side_drop_prob": 0.035,
        "insert_prob": 0.0,
        "repair_prob": 0.0,
        "repair_level_threshold": -1,
        "repair_volume_scale": 0.50,
        "spread_scales": {
            "tight": 0.90,
            "normal": 1.0,
            "wide": 1.10,
            "one_sided": 1.05,
        },
    },
    "spread_scaled": {
        "sticky_prob": 0.35,
        "side_drop_prob": 0.0,
        "insert_prob": 0.0,
        "repair_prob": 0.0,
        "repair_level_threshold": -1,
        "repair_volume_scale": 0.50,
        "spread_scales": {
            "tight": 0.75,
            "normal": 1.0,
            "wide": 1.35,
            "one_sided": 1.15,
        },
    },
}
DEFAULT_PATH_PROFILE_SUITE = ["iid", "sticky"]


def load_trader_class(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load trader from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Trader


def get_path_profile(name: str) -> Dict:
    if name not in PATH_PROFILES:
        known = ", ".join(sorted(PATH_PROFILES))
        raise ValueError(f"Unknown path profile '{name}'. Known: {known}")
    profile = deepcopy(PATH_PROFILES[name])
    profile["name"] = name
    return profile


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


def load_prices(path: Path) -> Dict[int, Dict[str, Dict[str, str]]]:
    grouped: Dict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            grouped[int(row["timestamp"])][row["product"]] = row
    return dict(sorted(grouped.items()))


def load_trades(path: Path) -> Dict[Tuple[int, str], List[Trade]]:
    grouped: Dict[Tuple[int, str], List[Trade]] = defaultdict(list)
    with path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            timestamp = int(float(row["timestamp"]))
            product = row["symbol"]
            grouped[(timestamp, product)].append(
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


def raw_side_levels(row: Dict[str, str], side: str) -> List[Tuple[int, int]]:
    levels: List[Tuple[int, int]] = []
    for level in [1, 2, 3]:
        price = row.get(f"{side}_price_{level}")
        volume = row.get(f"{side}_volume_{level}")
        if present(price) and present(volume):
            levels.append((int(float(price)), abs(int(float(volume)))))
    if side == "bid":
        return sorted(levels, reverse=True)
    return sorted(levels)


def raw_spread_bucket(row: Dict[str, str]) -> str:
    best_bid = row.get("bid_price_1")
    best_ask = row.get("ask_price_1")
    if present(best_bid) and present(best_ask):
        spread = int(float(best_ask)) - int(float(best_bid))
        if spread <= 8:
            return "tight"
        if spread <= 14:
            return "normal"
        return "wide"
    return "one_sided"


def profile_mask_probability(profile: Dict, base_mask_prob: float, row: Dict[str, str]) -> float:
    spread_key = raw_spread_bucket(row)
    scale = profile["spread_scales"].get(spread_key, 1.0)
    return max(0.0, min(1.0, base_mask_prob * scale))


def should_keep_quote(
    rng: random.Random,
    profile: Dict,
    profile_state: Dict[Tuple[str, str, int], bool],
    quote_key: Tuple[str, str, int],
    effective_mask_prob: float,
) -> bool:
    sticky_prob = profile.get("sticky_prob", 0.0)
    previous_masked = profile_state.get(quote_key)
    if previous_masked is not None and rng.random() < sticky_prob:
        masked = previous_masked
    else:
        masked = rng.random() < effective_mask_prob
    profile_state[quote_key] = masked
    return not masked


def build_profiled_order_depth(
    row: Dict[str, str],
    rng: random.Random,
    profile: Dict,
    profile_state: Dict[Tuple[str, str, int], bool],
    base_mask_prob: float,
) -> OrderDepth:
    depth = OrderDepth()
    effective_mask_prob = profile_mask_probability(profile, base_mask_prob, row)
    forced_drop_side = None
    if rng.random() < profile.get("side_drop_prob", 0.0):
        forced_drop_side = "bid" if rng.random() < 0.5 else "ask"

    for level in [1, 2, 3]:
        bid_price = row.get(f"bid_price_{level}")
        bid_volume = row.get(f"bid_volume_{level}")
        ask_price = row.get(f"ask_price_{level}")
        ask_volume = row.get(f"ask_volume_{level}")

        if forced_drop_side != "bid" and present(bid_price) and present(bid_volume):
            if should_keep_quote(
                rng,
                profile,
                profile_state,
                (row["product"], "bid", level),
                effective_mask_prob,
            ):
                depth.buy_orders[int(float(bid_price))] = int(float(bid_volume))
        if forced_drop_side != "ask" and present(ask_price) and present(ask_volume):
            if should_keep_quote(
                rng,
                profile,
                profile_state,
                (row["product"], "ask", level),
                effective_mask_prob,
            ):
                depth.sell_orders[int(float(ask_price))] = -abs(int(float(ask_volume)))
    maybe_restore_masked_level(depth, row, rng, profile)
    maybe_insert_hidden_quote(depth, row, rng, profile)
    return depth


def maybe_restore_masked_level(depth: OrderDepth, row: Dict[str, str], rng: random.Random, profile: Dict) -> None:
    repair_prob = profile.get("repair_prob", 0.0)
    if repair_prob <= 0.0 or rng.random() >= repair_prob:
        return

    level_threshold = int(profile.get("repair_level_threshold", -1))
    volume_scale = float(profile.get("repair_volume_scale", 0.50))
    candidates: List[Tuple[int, str, int, int]] = []
    for side in ["bid", "ask"]:
        raw_levels = raw_side_levels(row, side)
        visible_levels = depth.buy_orders if side == "bid" else depth.sell_orders
        visible_count = len(visible_levels)
        if visible_count > level_threshold or len(raw_levels) <= visible_count:
            continue

        missing_levels = [(price, volume) for price, volume in raw_levels if price not in visible_levels]
        if not missing_levels:
            continue

        best_missing_price, best_missing_volume = missing_levels[0]
        priority = 0 if visible_count == 0 else 1
        candidates.append((priority, side, best_missing_price, best_missing_volume))

    if not candidates:
        return

    best_priority = min(item[0] for item in candidates)
    eligible = [item for item in candidates if item[0] == best_priority]
    _, side, price, volume = eligible[rng.randrange(len(eligible))]
    restored_volume = max(1, int(round(volume * volume_scale)))
    if side == "bid":
        depth.buy_orders[price] = restored_volume
    else:
        depth.sell_orders[price] = -restored_volume


def maybe_insert_hidden_quote(depth: OrderDepth, row: Dict[str, str], rng: random.Random, profile: Dict) -> None:
    if rng.random() >= profile.get("insert_prob", 0.0):
        return

    candidates: List[Tuple[str, int, int]] = []
    for side in ["bid", "ask"]:
        prices: List[int] = []
        vols: List[int] = []
        for level in [1, 2, 3]:
            price = row.get(f"{side}_price_{level}")
            volume = row.get(f"{side}_volume_{level}")
            if present(price) and present(volume):
                prices.append(int(float(price)))
                vols.append(abs(int(float(volume))))
        if len(prices) >= 2:
            for left, right, vol_left, vol_right in zip(prices, prices[1:], vols, vols[1:]):
                gap = abs(left - right)
                if gap <= 1:
                    continue
                if side == "bid":
                    insert_price = left - 1
                    if insert_price in depth.buy_orders:
                        continue
                    insert_volume = max(1, min(vol_left, vol_right) // 2)
                    candidates.append((side, insert_price, insert_volume))
                else:
                    insert_price = left + 1
                    if insert_price in depth.sell_orders:
                        continue
                    insert_volume = max(1, min(vol_left, vol_right) // 2)
                    candidates.append((side, insert_price, insert_volume))

    if not candidates:
        return

    side, price, volume = candidates[rng.randrange(len(candidates))]
    if side == "bid":
        depth.buy_orders[price] = volume
    else:
        depth.sell_orders[price] = -volume


def masked_depth(depth: OrderDepth, rng: random.Random, mask_prob: float) -> OrderDepth:
    masked = OrderDepth()
    for price, volume in depth.buy_orders.items():
        if rng.random() >= mask_prob:
            masked.buy_orders[price] = volume
    for price, volume in depth.sell_orders.items():
        if rng.random() >= mask_prob:
            masked.sell_orders[price] = volume
    return masked


def depth_mid(depth: OrderDepth) -> float:
    best_bid = max(depth.buy_orders) if depth.buy_orders else None
    best_ask = min(depth.sell_orders) if depth.sell_orders else None
    if best_bid is not None and best_ask is not None:
        return (best_bid + best_ask) / 2.0
    if best_bid is not None:
        return float(best_bid)
    if best_ask is not None:
        return float(best_ask)
    return 0.0


def copy_depth(depth: OrderDepth) -> OrderDepth:
    copied = OrderDepth()
    copied.buy_orders = dict(depth.buy_orders)
    copied.sell_orders = dict(depth.sell_orders)
    return copied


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


def simulate_immediate_fills(
    product: str,
    orders: List[Order],
    depth: OrderDepth,
    timestamp: int,
) -> Tuple[List[Trade], List[Order], int, int]:
    buy_levels = sorted(depth.buy_orders.items(), reverse=True)
    sell_levels = sorted(depth.sell_orders.items())
    fills: List[Trade] = []
    resting: List[Order] = []
    taker_qty = 0
    passive_rest_qty = 0

    for order in orders:
        remaining = order.quantity
        if remaining > 0:
            updated_sells: List[Tuple[int, int]] = []
            for price, signed_volume in sell_levels:
                available = -signed_volume
                if remaining > 0 and price <= order.price and available > 0:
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
                passive_rest_qty += remaining
        elif remaining < 0:
            remaining_sell = -remaining
            updated_buys: List[Tuple[int, int]] = []
            for price, available in buy_levels:
                if remaining_sell > 0 and price >= order.price and available > 0:
                    fill_qty = min(remaining_sell, available)
                    fills.append(Trade(product, price, fill_qty, buyer="BOT", seller="SUBMISSION", timestamp=timestamp))
                    remaining_sell -= fill_qty
                    taker_qty += fill_qty
                    available -= fill_qty
                if available > 0:
                    updated_buys.append((price, available))
            buy_levels = updated_buys
            if remaining_sell > 0:
                resting.append(Order(product, order.price, -remaining_sell))
                passive_rest_qty += remaining_sell

    return fills, resting, taker_qty, passive_rest_qty


def infer_passive_volume(next_trades: List[Trade], side: str, price: int) -> int:
    volume = 0
    for trade in next_trades:
        quantity = abs(trade.quantity)
        if side == "buy" and trade.price <= price:
            volume += quantity
        elif side == "sell" and trade.price >= price:
            volume += quantity
    return volume


def simulate_passive_fills(
    product: str,
    resting: List[Order],
    next_depth: Optional[OrderDepth],
    next_trades: List[Trade],
    timestamp: int,
    next_timestamp: int,
    queue_share: float,
) -> Tuple[List[Trade], int]:
    if not resting:
        return [], 0

    fills: List[Trade] = []
    passive_fill_qty = 0
    next_best_bid = max(next_depth.buy_orders) if next_depth and next_depth.buy_orders else None
    next_best_ask = min(next_depth.sell_orders) if next_depth and next_depth.sell_orders else None

    buy_resting = sorted((order for order in resting if order.quantity > 0), key=lambda order: order.price, reverse=True)
    sell_resting = sorted((order for order in resting if order.quantity < 0), key=lambda order: order.price)

    for order in buy_resting:
        remaining = order.quantity
        if next_best_ask is not None and next_best_ask <= order.price:
            fill_qty = remaining
        else:
            fill_qty = min(remaining, int(round(infer_passive_volume(next_trades, "buy", order.price) * queue_share)))
        if fill_qty <= 0:
            continue
        fills.append(Trade(product, order.price, fill_qty, buyer="SUBMISSION", seller="BOT", timestamp=next_timestamp))
        passive_fill_qty += fill_qty

    for order in sell_resting:
        remaining = -order.quantity
        if next_best_bid is not None and next_best_bid >= order.price:
            fill_qty = remaining
        else:
            fill_qty = min(remaining, int(round(infer_passive_volume(next_trades, "sell", order.price) * queue_share)))
        if fill_qty <= 0:
            continue
        fills.append(Trade(product, order.price, fill_qty, buyer="BOT", seller="SUBMISSION", timestamp=next_timestamp))
        passive_fill_qty += fill_qty

    return fills, passive_fill_qty


def apply_fills(
    positions: Dict[str, int],
    cash: Dict[str, float],
    fills: List[Trade],
) -> None:
    for fill in fills:
        qty = abs(fill.quantity)
        if fill.buyer == "SUBMISSION":
            positions[fill.symbol] += qty
            cash[fill.symbol] -= fill.price * qty
        elif fill.seller == "SUBMISSION":
            positions[fill.symbol] -= qty
            cash[fill.symbol] += fill.price * qty


def fill_signed_qty(fill: Trade) -> int:
    qty = abs(fill.quantity)
    if fill.buyer == "SUBMISSION":
        return qty
    if fill.seller == "SUBMISSION":
        return -qty
    return 0


def apply_fills_to_lots(
    lots_by_product: Dict[str, List[Dict[str, object]]],
    fills: List[Trade],
    origin_bucket_by_product: Dict[str, str],
) -> None:
    apply_fills_to_lots_with_fragments(lots_by_product, fills, origin_bucket_by_product)


def apply_fills_to_lots_with_fragments(
    lots_by_product: Dict[str, List[Dict[str, object]]],
    fills: List[Trade],
    origin_bucket_by_product: Dict[str, str],
) -> List[Dict[str, object]]:
    fragments: List[Dict[str, object]] = []
    for fill in fills:
        signed_qty = fill_signed_qty(fill)
        if signed_qty == 0:
            continue

        product_lots = lots_by_product.setdefault(fill.symbol, [])
        remaining = signed_qty
        next_lots: List[Dict[str, object]] = []
        for lot in product_lots:
            lot_qty = int(lot["qty"])
            if remaining != 0 and lot_qty != 0 and lot_qty * remaining < 0:
                matched = min(abs(lot_qty), abs(remaining))
                matched_signed = matched if signed_qty > 0 else -matched
                fragments.append(
                    {
                        "symbol": fill.symbol,
                        "origin_bucket": str(lot["origin_bucket"]),
                        "signed_qty": matched_signed,
                        "price": fill.price,
                        "entry_price": float(lot.get("entry_price", fill.price)),
                        "fragment_type": "close",
                    }
                )
                lot_qty += matched if lot_qty < 0 else -matched
                remaining += matched if remaining < 0 else -matched
            if lot_qty != 0:
                next_lots.append(
                    {
                        "qty": lot_qty,
                        "origin_bucket": lot["origin_bucket"],
                        "entry_price": float(lot.get("entry_price", fill.price)),
                    }
                )
        if remaining != 0:
            origin_bucket = origin_bucket_by_product.get(fill.symbol, f"{fill.symbol}|unknown")
            next_lots.append(
                {
                    "qty": remaining,
                    "origin_bucket": origin_bucket,
                    "entry_price": float(fill.price),
                }
            )
            fragments.append(
                {
                    "symbol": fill.symbol,
                    "origin_bucket": origin_bucket,
                    "signed_qty": remaining,
                    "price": fill.price,
                    "entry_price": float(fill.price),
                    "fragment_type": "open",
                }
            )
        lots_by_product[fill.symbol] = next_lots
    return fragments


def attribute_lot_carry(
    bucket_stats: DefaultDict[str, Dict[str, float]],
    lots_by_product: Dict[str, List[Dict[str, object]]],
    price_deltas: Dict[str, float],
) -> None:
    for product, lots in lots_by_product.items():
        price_delta = price_deltas.get(product, 0.0)
        if price_delta == 0.0:
            continue
        for lot in lots:
            bucket_stats[str(lot["origin_bucket"])]["inventory_carry_pnl"] += int(lot["qty"]) * price_delta


def attribute_lot_state(
    bucket_stats: DefaultDict[str, Dict[str, float]],
    lots_by_product: Dict[str, List[Dict[str, object]]],
) -> None:
    bucket_abs_position: Dict[str, int] = defaultdict(int)
    for lots in lots_by_product.values():
        for lot in lots:
            bucket_abs_position[str(lot["origin_bucket"])] += abs(int(lot["qty"]))
    for bucket, abs_qty in bucket_abs_position.items():
        bucket_stats[bucket]["attribution_steps"] += 1
        bucket_stats[bucket]["abs_position_sum"] += abs_qty
        bucket_stats[bucket]["max_abs_position"] = max(bucket_stats[bucket]["max_abs_position"], abs_qty)


def attribute_lot_forced_exit(
    bucket_stats: DefaultDict[str, Dict[str, float]],
    lots_by_product: Dict[str, List[Dict[str, object]]],
    exit_prices: Dict[str, float],
    mark_prices: Dict[str, float],
) -> None:
    for product, lots in lots_by_product.items():
        exit_price = exit_prices.get(product)
        mark_price = mark_prices.get(product)
        if exit_price is None or mark_price is None:
            continue
        for lot in lots:
            bucket_stats[str(lot["origin_bucket"])]["forced_exit_pnl"] += int(lot["qty"]) * (exit_price - mark_price)


def conservative_exit_price(depth: OrderDepth, fallback_mid: float, signed_position: int) -> float:
    if signed_position > 0:
        if depth.buy_orders:
            return float(max(depth.buy_orders))
        if depth.sell_orders:
            return float(min(depth.sell_orders) - 2)
        return fallback_mid - 2.0
    if signed_position < 0:
        if depth.sell_orders:
            return float(min(depth.sell_orders))
        if depth.buy_orders:
            return float(max(depth.buy_orders) + 2)
        return fallback_mid + 2.0
    return fallback_mid


def liquidate_positions(
    positions: Dict[str, int],
    cash: Dict[str, float],
    order_depths: Dict[str, OrderDepth],
    mids: Dict[str, float],
) -> Dict[str, float]:
    liquidation_stats: Dict[str, float] = defaultdict(float)
    for product in PRODUCTS:
        signed_position = positions.get(product, 0)
        if signed_position == 0:
            continue
        depth = order_depths.get(product, OrderDepth())
        fallback_mid = mids.get(product, depth_mid(depth))
        exit_price = conservative_exit_price(depth, fallback_mid, signed_position)
        liquidation_stats[f"{product}_forced_exit_qty"] += abs(signed_position)
        liquidation_stats[f"{product}_forced_exit_pnl"] += signed_position * (exit_price - fallback_mid)
        if signed_position > 0:
            cash[product] += signed_position * exit_price
        else:
            cash[product] -= abs(signed_position) * exit_price
        positions[product] = 0
    return dict(liquidation_stats)


def liquidation_prices(order_depths: Dict[str, OrderDepth], mids: Dict[str, float]) -> Dict[str, float]:
    exit_prices: Dict[str, float] = {}
    for product in PRODUCTS:
        depth = order_depths.get(product, OrderDepth())
        mark_price = mids.get(product, depth_mid(depth))
        if depth.buy_orders:
            long_exit = float(max(depth.buy_orders))
        elif depth.sell_orders:
            long_exit = float(min(depth.sell_orders) - 2)
        else:
            long_exit = mark_price - 2.0

        if depth.sell_orders:
            short_exit = float(min(depth.sell_orders))
        elif depth.buy_orders:
            short_exit = float(max(depth.buy_orders) + 2)
        else:
            short_exit = mark_price + 2.0
        exit_prices[f"{product}_long"] = long_exit
        exit_prices[f"{product}_short"] = short_exit
    return exit_prices


def summarize_values(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    q1_index = max(0, min(len(ordered) - 1, len(ordered) // 4))
    return {
        "count": len(values),
        "mean": sum(values) / len(values),
        "median": ordered[len(ordered) // 2],
        "min": ordered[0],
        "max": ordered[-1],
        "q1_like": ordered[q1_index],
    }


def normalize_day_selector(value: str) -> str:
    return value.strip().lower()


def price_files_for_root(prices_root: Path, selected_days: Optional[List[str]] = None) -> List[Path]:
    price_files = sorted(prices_root.glob("prices_round_*_day_*.csv"))
    if not price_files:
        price_files = sorted(prices_root.glob("prices_*.csv"))
    if not selected_days:
        return price_files

    selectors = {
        normalize_day_selector(value)
        for value in selected_days
        if value is not None and str(value).strip()
    }
    matched = [path for path in price_files if _price_file_matches(path, selectors)]
    if not matched:
        known = ", ".join(path.name for path in price_files)
        requested = ", ".join(sorted(selectors))
        raise ValueError(f"No price files matched selectors [{requested}] under {prices_root}. Known: {known}")
    return matched


def _price_file_matches(path: Path, selectors: set[str]) -> bool:
    candidates = {
        normalize_day_selector(path.name),
        normalize_day_selector(path.stem),
    }
    match = re.search(r"day_(-?\d+)", path.stem.lower())
    if match:
        day_token = match.group(1)
        candidates.add(day_token)
        candidates.add(f"day_{day_token}")
    return any(candidate in selectors for candidate in candidates)


def build_timeline(
    prices_root: Path,
    mask_prob: float,
    seed: int,
    path_profile: str = "iid",
    selected_days: Optional[List[str]] = None,
) -> List[Dict]:
    rng = random.Random(seed)
    profile = get_path_profile(path_profile)
    timeline: List[Dict] = []
    price_files = price_files_for_root(prices_root, selected_days=selected_days)
    for price_path in price_files:
        trades = load_trades(price_path.with_name(price_path.name.replace("prices_", "trades_")))
        rows_by_timestamp = load_prices(price_path)
        first = True
        profile_state: Dict[Tuple[str, str, int], bool] = {}
        last_valid_mids: Dict[str, float] = {}
        for timestamp, product_rows in rows_by_timestamp.items():
            order_depths: Dict[str, OrderDepth] = {}
            market_trades: Dict[str, List[Trade]] = {}
            mids: Dict[str, float] = {}
            masked_empty: Dict[str, bool] = {}
            for product, row in product_rows.items():
                raw_depth = build_order_depth(row)
                depth = build_profiled_order_depth(row, rng, profile, profile_state, mask_prob)
                order_depths[product] = depth
                market_trades[product] = trades[(timestamp, product)]
                is_empty = not depth.buy_orders and not depth.sell_orders
                masked_empty[product] = is_empty
                if is_empty:
                    mids[product] = last_valid_mids.get(product, depth_mid(raw_depth))
                else:
                    mids[product] = depth_mid(depth)
                    last_valid_mids[product] = mids[product]
            timeline.append(
                {
                    "timestamp": timestamp,
                    "reset": first,
                    "order_depths": order_depths,
                    "market_trades": market_trades,
                    "mids": mids,
                    "masked_empty": masked_empty,
                    "path_profile": path_profile,
                }
            )
            first = False
    return timeline
