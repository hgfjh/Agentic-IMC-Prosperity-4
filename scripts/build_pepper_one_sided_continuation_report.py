import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm import INTARIAN_PEPPER_ROOT, Trader
from datamodel import OrderDepth

HORIZONS = {"m1": 1, "m3": 3, "m5": 5}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantify Pepper one-sided continuation more exactly.")
    parser.add_argument(
        "--round-roots",
        nargs="+",
        default=[str(ROOT / "ROUND_1"), str(ROOT / "ROUND_2")],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "pepper_one_sided_continuation_report.json",
    )
    return parser.parse_args()


def present(value: Optional[str]) -> bool:
    return value not in ("", None)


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


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    n = len(ordered)
    return {
        "count": n,
        "mean": sum(ordered) / n,
        "median": ordered[n // 2],
        "q1": ordered[max(0, n // 4)],
        "q3": ordered[min(n - 1, (3 * n) // 4)],
        "min": ordered[0],
        "max": ordered[-1],
        "stdev": statistics.pstdev(ordered) if n > 1 else 0.0,
        "hit_rate": sum(value > 0.0 for value in ordered) / n,
    }


def safe_div(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def load_pepper_rows(price_path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with price_path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            if row["product"] == INTARIAN_PEPPER_ROOT:
                rows.append(row)
    return rows


def state_name(one_sided: int) -> str:
    return "one_sided_bid" if one_sided == 1 else "one_sided_ask"


def main() -> None:
    args = parse_args()
    trader = Trader()

    per_round_markouts: DefaultDict[str, DefaultDict[str, DefaultDict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    per_round_raw: DefaultDict[str, DefaultDict[str, DefaultDict[str, List[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    per_round_persistence: DefaultDict[str, DefaultDict[str, DefaultDict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    per_round_position: DefaultDict[str, DefaultDict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

    for round_root_str in args.round_roots:
        round_root = Path(round_root_str)
        round_name = round_root.name
        for price_path in sorted(round_root.glob("prices*.csv")):
            rows = load_pepper_rows(price_path)
            snapshots = []
            for row in rows:
                snapshot = trader.build_snapshot(INTARIAN_PEPPER_ROOT, build_order_depth(row))
                snapshots.append(snapshot)

            for index, snapshot in enumerate(snapshots):
                if snapshot is None or snapshot.one_sided == 0:
                    continue
                label = state_name(snapshot.one_sided)
                signed_direction = 1.0 if snapshot.one_sided == 1 else -1.0

                per_round_position[round_name][label].append(index)
                for horizon, step in HORIZONS.items():
                    future_index = index + step
                    if future_index >= len(snapshots):
                        continue
                    future_snapshot = snapshots[future_index]
                    if future_snapshot is None:
                        continue
                    raw_delta = future_snapshot.mid - snapshot.mid
                    signed_delta = signed_direction * raw_delta
                    per_round_markouts[round_name][label][horizon].append(signed_delta)
                    per_round_raw[round_name][label][horizon].append(raw_delta)

                    same_state = (
                        future_snapshot is not None and future_snapshot.one_sided == snapshot.one_sided
                    )
                    flipped_state = (
                        future_snapshot is not None and future_snapshot.one_sided == -snapshot.one_sided
                    )
                    two_sided = future_snapshot is not None and future_snapshot.one_sided == 0
                    per_round_persistence[round_name][label][f"{horizon}_same"] += int(same_state)
                    per_round_persistence[round_name][label][f"{horizon}_flip"] += int(flipped_state)
                    per_round_persistence[round_name][label][f"{horizon}_two_sided"] += int(two_sided)
                    per_round_persistence[round_name][label][f"{horizon}_count"] += 1

    output = {
        "metadata": {
            "round_roots": [str(Path(root)) for root in args.round_roots],
        },
        "per_round": {},
    }

    for round_name in sorted(per_round_markouts):
        output["per_round"][round_name] = {}
        for label in sorted(per_round_markouts[round_name]):
            label_output: Dict[str, object] = {
                "sample_count": len(per_round_position[round_name][label]),
                "horizons": {},
            }
            for horizon in HORIZONS:
                count = per_round_persistence[round_name][label][f"{horizon}_count"]
                label_output["horizons"][horizon] = {
                    "signed_markout": summarize(per_round_markouts[round_name][label][horizon]),
                    "raw_mid_delta": summarize(per_round_raw[round_name][label][horizon]),
                    "same_state_rate": safe_div(
                        per_round_persistence[round_name][label][f"{horizon}_same"],
                        count,
                    ),
                    "flip_state_rate": safe_div(
                        per_round_persistence[round_name][label][f"{horizon}_flip"],
                        count,
                    ),
                    "two_sided_rate": safe_div(
                        per_round_persistence[round_name][label][f"{horizon}_two_sided"],
                        count,
                    ),
                }
            output["per_round"][round_name][label] = label_output

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote Pepper one-sided continuation report to {args.output}")


if __name__ == "__main__":
    main()
