import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import OrderDepth
from replay_utils import ASH_COATED_OSMIUM, build_profiled_order_depth, get_path_profile, load_trader_class


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research Osmium reserve-ladder states on Round 2 sample books.")
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument(
        "--trader-source",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "295019.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "osmium_reserve_ladder_summary.json",
    )
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--path-profile", type=str, default="iid")
    return parser.parse_args()


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


def load_prices(path: Path) -> List[Dict[str, str]]:
    with path.open() as handle:
        return [row for row in csv.DictReader(handle, delimiter=";") if row["product"] == ASH_COATED_OSMIUM]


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


def reserve_state(snapshot, model, trader, timestamp: int) -> int:
    late_penalty = trader.late_factor(ASH_COATED_OSMIUM, timestamp)
    signal = trader.osmium_reserve_ladder_signal(snapshot, model, late_penalty)
    if signal > 0.0:
        return 1
    if signal < 0.0:
        return -1
    return 0


def summarize(values: List[float]) -> Dict[str, float]:
    count = len(values)
    return {
        "count": count,
        "avg": sum(values) / count if count else 0.0,
        "hit_rate": sum(value > 0.0 for value in values) / count if count else 0.0,
    }


def main() -> None:
    args = parse_args()
    trader_cls = load_trader_class(args.trader_source, "reserve_ladder_research_mod")
    trader = trader_cls()
    profile = get_path_profile(args.path_profile)
    overall: Dict[str, List[float]] = defaultdict(list)
    per_day: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    spread_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    mask_survival: Dict[str, List[float]] = defaultdict(list)

    price_files = sorted(args.prices_root.glob("prices_round_2_day_*.csv"))
    for price_path in price_files:
        day = price_path.stem.replace("prices_round_2_day_", "")
        rows = load_prices(price_path)
        states: Dict[str, float] = {}
        snapshots: List[Tuple[Dict[str, str], object, object, int]] = []
        rngs = [random.Random(seed) for seed in range(args.seeds)]
        seed_states = [dict() for _ in range(args.seeds)]
        profile_states = [dict() for _ in range(args.seeds)]
        masked_directions: List[List[int]] = [[] for _ in range(args.seeds)]
        for row in rows:
            timestamp = int(row["timestamp"])
            depth = build_order_depth(row)
            snapshot = trader.build_snapshot(ASH_COATED_OSMIUM, depth)
            if snapshot is None:
                continue
            states = trader.update_online_state(ASH_COATED_OSMIUM, snapshot, [], [], states)
            model = trader.model_osmium(timestamp, snapshot, 0, states)
            snapshots.append((row, snapshot, model, timestamp))

            for index, rng in enumerate(rngs):
                masked_depth = build_profiled_order_depth(row, rng, profile, profile_states[index], args.mask_prob)
                masked_snapshot = trader.build_snapshot(ASH_COATED_OSMIUM, masked_depth)
                if masked_snapshot is None:
                    seed_states[index] = {}
                    masked_directions[index].append(0)
                    continue
                current_state = seed_states[index]
                current_state = trader.update_online_state(ASH_COATED_OSMIUM, masked_snapshot, [], [], current_state)
                seed_states[index] = current_state
                masked_model = trader.model_osmium(timestamp, masked_snapshot, 0, current_state)
                masked_directions[index].append(reserve_state(masked_snapshot, masked_model, trader, timestamp))

        for index in range(len(snapshots) - 5):
            row, snapshot, model, timestamp = snapshots[index]
            future_snapshot = snapshots[index + 3][1]
            direction = reserve_state(snapshot, model, trader, timestamp)
            if direction == 0:
                continue

            markout_1 = direction * (snapshots[index + 1][1].mid - snapshot.mid)
            markout_3 = direction * (future_snapshot.mid - snapshot.mid)
            markout_5 = direction * (snapshots[index + 5][1].mid - snapshot.mid)
            key = "bull" if direction > 0 else "bear"
            overall[f"{key}_m1"].append(markout_1)
            overall[f"{key}_m3"].append(markout_3)
            overall[f"{key}_m5"].append(markout_5)
            overall[f"{key}_alpha"].append(direction * model.alpha)
            overall[f"{key}_target"].append(direction * model.target_position)
            per_day[day][f"{key}_m3"].append(markout_3)
            spread_counts[key][spread_bucket(snapshot.spread)] += 1

            survived = sum(masked_directions[seed_index][index] == direction for seed_index in range(args.seeds))
            mask_survival[key].append(survived / args.seeds)

    output = {
        "metadata": {
            "days": [path.name for path in price_files],
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "path_profile": args.path_profile,
            "trader_source": str(args.trader_source),
        },
        "bull": {
            "m1": summarize(overall["bull_m1"]),
            "m3": summarize(overall["bull_m3"]),
            "m5": summarize(overall["bull_m5"]),
            "avg_alpha": sum(overall["bull_alpha"]) / max(len(overall["bull_alpha"]), 1),
            "avg_target": sum(overall["bull_target"]) / max(len(overall["bull_target"]), 1),
            "spread_counts": dict(spread_counts["bull"]),
            "mask_survival": summarize(mask_survival["bull"]),
            "per_day_m3": {
                day: summarize(values["bull_m3"]) for day, values in sorted(per_day.items()) if values["bull_m3"]
            },
        },
        "bear": {
            "m1": summarize(overall["bear_m1"]),
            "m3": summarize(overall["bear_m3"]),
            "m5": summarize(overall["bear_m5"]),
            "avg_alpha": sum(overall["bear_alpha"]) / max(len(overall["bear_alpha"]), 1),
            "avg_target": sum(overall["bear_target"]) / max(len(overall["bear_target"]), 1),
            "spread_counts": dict(spread_counts["bear"]),
            "mask_survival": summarize(mask_survival["bear"]),
            "per_day_m3": {
                day: summarize(values["bear_m3"]) for day, values in sorted(per_day.items()) if values["bear_m3"]
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote reserve-ladder research to {args.output}")


if __name__ == "__main__":
    main()
