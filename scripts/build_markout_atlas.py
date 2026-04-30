import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple


DAY_END_TIMESTAMP = 100000
HORIZONS = {"m1": 1, "m3": 3, "m5": 5, "final": -1}
MIN_COUNT = 20
MIN_QTY = 60


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build coarse own-fill markout atlas from Prosperity logs.")
    parser.add_argument("--logs-root", type=Path, default=root / "PERFORMANCE_LOGS")
    parser.add_argument("--output", type=Path, default=root / "tasks" / "generated" / "markout_atlas.json")
    return parser.parse_args()


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


def load_log(path: Path) -> Dict:
    return json.loads(path.read_text())


def parse_activities(text: str) -> Tuple[Dict[Tuple[str, int], Dict[str, str]], Dict[str, List[Tuple[int, float]]]]:
    lines = [line for line in text.splitlines() if line.strip()]
    rows = list(csv.DictReader(lines, delimiter=";"))
    row_map: Dict[Tuple[str, int], Dict[str, str]] = {}
    mid_series: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for row in rows:
        product = row["product"]
        timestamp = int(row["timestamp"])
        row_map[(product, timestamp)] = row
        mid_series[product].append((timestamp, float(row["mid_price"])))
    for values in mid_series.values():
        values.sort()
    return row_map, mid_series


def infer_side(trade: Dict) -> Optional[str]:
    if trade.get("buyer") == "SUBMISSION":
        return "buy"
    if trade.get("seller") == "SUBMISSION":
        return "sell"
    return None


def best_quotes(row: Dict[str, str]) -> Tuple[Optional[float], Optional[float]]:
    best_bid = float(row["bid_price_1"]) if present(row.get("bid_price_1")) else None
    best_ask = float(row["ask_price_1"]) if present(row.get("ask_price_1")) else None
    return best_bid, best_ask


def infer_intent(side: str, price: float, row: Dict[str, str]) -> str:
    best_bid, best_ask = best_quotes(row)
    if side == "buy" and best_ask is not None and price >= best_ask - 1e-9:
        return "taker"
    if side == "sell" and best_bid is not None and price <= best_bid + 1e-9:
        return "taker"
    return "passive"


def compute_spread(row: Dict[str, str]) -> Optional[float]:
    best_bid, best_ask = best_quotes(row)
    if best_bid is None or best_ask is None:
        return None
    return best_ask - best_bid


def spread_bucket(spread: Optional[float]) -> str:
    if spread is None:
        return "unknown"
    if spread <= 8.0:
        return "tight"
    if spread <= 14.0:
        return "normal"
    return "wide"


def one_sided_bucket(row: Dict[str, str]) -> str:
    has_bid = present(row.get("bid_price_1"))
    has_ask = present(row.get("ask_price_1"))
    if has_bid and has_ask:
        return "two"
    if has_bid:
        return "bid"
    if has_ask:
        return "ask"
    return "none"


def time_bucket(timestamp: int) -> str:
    progress = timestamp / DAY_END_TIMESTAMP
    if progress < 0.33:
        return "early"
    if progress < 0.75:
        return "mid"
    return "late"


def markout(mid_now: float, future_mid: float, price: float, side: str) -> Tuple[float, float]:
    entry_edge = mid_now - price if side == "buy" else price - mid_now
    future_edge = future_mid - price if side == "buy" else price - future_mid
    return entry_edge, future_edge


def future_mid(series: List[Tuple[int, float]], index: int, horizon: int) -> Optional[float]:
    future_index = len(series) - 1 if horizon < 0 else index + horizon
    if future_index >= len(series):
        return None
    return series[future_index][1]


def make_key(parts: List[str]) -> str:
    return "|".join(parts)


def accumulate(stats: Dict[str, float], quantity: int, entry_edge: float, future_edges: Dict[str, float]) -> None:
    stats["count"] += 1
    stats["qty"] += quantity
    stats["entry_edge_sum"] += entry_edge
    for horizon, edge in future_edges.items():
        stats[f"{horizon}_sum"] += edge
        if horizon == "m3" and edge > 0.0:
            stats["win3"] += 1
        if horizon == "final" and edge > 0.0:
            stats["win_final"] += 1
        stats[f"{horizon}_realized_sum"] += edge * quantity


def empty_stats() -> Dict[str, float]:
    return defaultdict(float)


def finalize_stats(stats_map: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    final: Dict[str, Dict[str, float]] = {}
    for key, stats in stats_map.items():
        count = int(stats["count"])
        qty = int(stats["qty"])
        if count == 0:
            continue
        final[key] = {
            "count": count,
            "qty": qty,
            "entry_edge": stats["entry_edge_sum"] / count,
            "m1": stats["m1_sum"] / count if count else 0.0,
            "m3": stats["m3_sum"] / count if count else 0.0,
            "m5": stats["m5_sum"] / count if count else 0.0,
            "final": stats["final_sum"] / count if count else 0.0,
            "win3": stats["win3"] / count if count else 0.0,
            "win_final": stats["win_final"] / count if count else 0.0,
            "m1_realized": stats["m1_realized_sum"] / max(qty, 1),
            "m3_realized": stats["m3_realized_sum"] / max(qty, 1),
            "m5_realized": stats["m5_realized_sum"] / max(qty, 1),
            "final_realized": stats["final_realized_sum"] / max(qty, 1),
        }
    return final


def choose_source(
    primary_key: str,
    keys: List[str],
    final_stats: Dict[str, Dict[str, float]],
) -> Tuple[str, Dict[str, float]]:
    for key in keys:
        stats = final_stats.get(key)
        if not stats:
            continue
        if stats["count"] >= MIN_COUNT or stats["qty"] >= MIN_QTY:
            return key, stats
    fallback = final_stats.get(primary_key)
    if fallback:
        return primary_key, fallback
    return "global", final_stats["global"]


def decision_from_stats(intent: str, stats: Dict[str, float]) -> Dict[str, float]:
    m3 = stats["final"]
    if intent == "passive":
        return {
            "passive_edge_delta": max(-0.75, min(0.75, -m3 / 8.0)),
            "passive_size_mult": max(0.80, min(1.20, 1.0 + m3 / 20.0)),
            "taker_threshold_delta": 0.0,
            "clear_threshold_delta": 0.0,
        }
    return {
        "passive_edge_delta": 0.0,
        "passive_size_mult": 1.0,
        "taker_threshold_delta": max(-0.75, min(0.75, -m3 / 8.0)),
        "clear_threshold_delta": max(-0.35, min(0.35, -m3 / 12.0)),
    }


def main() -> None:
    args = parse_args()
    primary_stats: Dict[str, Dict[str, float]] = defaultdict(empty_stats)
    fallback_stats: Dict[str, Dict[str, float]] = defaultdict(empty_stats)
    metadata_logs: List[str] = []

    for path in sorted(args.logs_root.rglob("*.log")):
        data = load_log(path)
        if "tradeHistory" not in data or "activitiesLog" not in data:
            continue
        metadata_logs.append(str(path.relative_to(args.logs_root.parent)))
        row_map, mid_series = parse_activities(data["activitiesLog"])
        mid_index = {
            product: {timestamp: idx for idx, (timestamp, _) in enumerate(series)}
            for product, series in mid_series.items()
        }

        for trade in data["tradeHistory"]:
            side = infer_side(trade)
            if side is None:
                continue

            product = trade["symbol"]
            timestamp = int(trade["timestamp"])
            row = row_map.get((product, timestamp))
            if row is None:
                continue
            series = mid_series.get(product)
            index = mid_index.get(product, {}).get(timestamp)
            if not series or index is None:
                continue

            price = float(trade["price"])
            quantity = abs(int(trade["quantity"]))
            mid_now = float(row["mid_price"])
            entry_edge, _ = markout(mid_now, mid_now, price, side)

            future_edges: Dict[str, float] = {}
            for horizon, steps in HORIZONS.items():
                future = future_mid(series, index, steps)
                if future is None:
                    future_edges[horizon] = 0.0
                    continue
                _, edge = markout(mid_now, future, price, side)
                future_edges[horizon] = edge

            intent = infer_intent(side, price, row)
            spread = compute_spread(row)
            primary_parts = [
                product,
                side,
                intent,
                spread_bucket(spread),
                one_sided_bucket(row),
                time_bucket(timestamp),
            ]
            primary_key = make_key(primary_parts)
            fallback_keys = [
                make_key([product, side, intent]),
                make_key([product, side]),
                "global",
            ]

            accumulate(primary_stats[primary_key], quantity, entry_edge, future_edges)
            for key in fallback_keys:
                accumulate(fallback_stats[key], quantity, entry_edge, future_edges)

    primary_final = finalize_stats(primary_stats)
    fallback_final = finalize_stats(fallback_stats)

    runtime_table: Dict[str, Dict[str, float]] = {}
    for primary_key in sorted(primary_final):
        product, side, intent, _, _, _ = primary_key.split("|")
        source_key, source_stats = choose_source(
            primary_key,
            [make_key([product, side, intent]), make_key([product, side]), "global"],
            {**fallback_final, **primary_final},
        )
        runtime_table[primary_key] = {
            "source_key": source_key,
            **decision_from_stats(intent, source_stats),
            "m3": source_stats["m3"],
            "final": source_stats["final"],
            "count": source_stats["count"],
            "qty": source_stats["qty"],
        }

    output = {
        "metadata": {
            "source_logs": metadata_logs,
            "primary_horizon": "final",
            "min_count": MIN_COUNT,
            "min_qty": MIN_QTY,
        },
        "bucket_stats": primary_final,
        "fallback_stats": fallback_final,
        "runtime_table": runtime_table,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote atlas to {args.output}")


if __name__ == "__main__":
    main()
