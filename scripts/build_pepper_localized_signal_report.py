import argparse
import csv
import json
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
    parser = argparse.ArgumentParser(description="Build localized Pepper signal report across ROUND_1 and ROUND_2.")
    parser.add_argument(
        "--round-roots",
        nargs="+",
        default=[str(ROOT / "ROUND_1"), str(ROOT / "ROUND_2")],
    )
    parser.add_argument("--selection-horizon", choices=list(HORIZONS), default="m3")
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--min-test-count", type=int, default=8)
    parser.add_argument("--sign-epsilon", type=float, default=0.10)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "pepper_localized_signal_report.json",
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


def load_rows(price_path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with price_path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            if row["product"] == INTARIAN_PEPPER_ROOT:
                rows.append(row)
    return rows


def sign(value: float, epsilon: float) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def empty_stats() -> Dict[str, float]:
    return defaultdict(float)


def update_stats(stats: Dict[str, float], markouts: Dict[str, float]) -> None:
    stats["count"] += 1
    for horizon, value in markouts.items():
        stats[f"{horizon}_sum"] += value
        stats[f"{horizon}_hit"] += value > 0.0


def finalize_stats(stats: Dict[str, float]) -> Dict[str, float]:
    count = int(stats["count"])
    if count == 0:
        return {"count": 0}
    return {
        "count": count,
        "m1": stats["m1_sum"] / count,
        "m3": stats["m3_sum"] / count,
        "m5": stats["m5_sum"] / count,
        "m1_hit": stats["m1_hit"] / count,
        "m3_hit": stats["m3_hit"] / count,
        "m5_hit": stats["m5_hit"] / count,
    }


def state_labels(snapshot, trader: Trader, sign_epsilon: float) -> List[Tuple[str, int]]:
    labels: List[Tuple[str, int]] = []
    if snapshot.one_sided == 1:
        labels.append(("one_sided_bid", 1))
        return labels
    if snapshot.one_sided == -1:
        labels.append(("one_sided_ask", -1))
        return labels

    spread_bucket = trader.spread_bucket(snapshot.spread)
    micro_offset = snapshot.microprice - snapshot.mid
    wall_offset = snapshot.wall_mid - snapshot.mid
    imbalance = snapshot.depth_imbalance

    micro_sign = sign(micro_offset, 0.25)
    wall_sign = sign(wall_offset, 0.25)
    imbalance_sign = sign(imbalance, 0.15)
    strong_micro = abs(micro_offset) >= 0.35
    strong_wall = abs(wall_offset) >= 0.35

    if micro_sign > 0:
        labels.append((f"{spread_bucket}|micro_up", 1))
    elif micro_sign < 0:
        labels.append((f"{spread_bucket}|micro_down", -1))

    if wall_sign > 0:
        labels.append((f"{spread_bucket}|wall_up", 1))
    elif wall_sign < 0:
        labels.append((f"{spread_bucket}|wall_down", -1))

    if micro_sign != 0 and micro_sign == wall_sign:
        if micro_sign > 0:
            labels.append((f"{spread_bucket}|align_bull", 1))
        else:
            labels.append((f"{spread_bucket}|align_bear", -1))
        if strong_micro and strong_wall:
            if micro_sign > 0:
                labels.append((f"{spread_bucket}|strong_align_bull", 1))
            else:
                labels.append((f"{spread_bucket}|strong_align_bear", -1))

    if micro_sign != 0 and wall_sign != 0 and micro_sign == -wall_sign:
        if micro_sign > 0:
            labels.append((f"{spread_bucket}|disagree_bull", 1))
        else:
            labels.append((f"{spread_bucket}|disagree_bear", -1))

    if micro_sign != 0 and micro_sign == imbalance_sign:
        if micro_sign > 0:
            labels.append((f"{spread_bucket}|micro_imbalance_align_bull", 1))
        else:
            labels.append((f"{spread_bucket}|micro_imbalance_align_bear", -1))

    if micro_sign != 0 and strong_micro and strong_wall and micro_sign == wall_sign:
        if micro_sign > 0:
            labels.append((f"{spread_bucket}|local_passive_bull", 1))
        else:
            labels.append((f"{spread_bucket}|local_passive_bear", -1))

    return labels


def summarize_train_test(
    per_round: Dict[str, Dict[str, Dict[str, float]]],
    selection_horizon: str,
    min_count: int,
    min_test_count: int,
    sign_epsilon: float,
) -> Dict[str, Dict[str, object]]:
    round_names = sorted(per_round)
    robust: Dict[str, Dict[str, object]] = {}
    if len(round_names) < 2:
        return robust

    train_round, test_round = round_names[0], round_names[1]
    all_states = sorted(set(per_round.get(train_round, {})) | set(per_round.get(test_round, {})))
    for state in all_states:
        train = per_round.get(train_round, {}).get(state)
        test = per_round.get(test_round, {}).get(state)
        if not train or not test:
            continue
        if train.get("count", 0) < min_count or test.get("count", 0) < min_test_count:
            continue

        train_dir = sign(train.get(selection_horizon, 0.0), sign_epsilon)
        test_dir = sign(test.get(selection_horizon, 0.0), sign_epsilon)
        if train_dir == 0 or test_dir == 0 or train_dir != test_dir:
            continue

        train_edge = train.get(selection_horizon, 0.0)
        test_edge = test.get(selection_horizon, 0.0)
        retention = (train_dir * test_edge) / max(abs(train_edge), sign_epsilon)
        robust[state] = {
            "direction": train_dir,
            "selection_horizon": selection_horizon,
            "rounds": {
                train_round: train,
                test_round: test,
            },
            "retention_ratio": retention,
            "min_count": min(train.get("count", 0), test.get("count", 0)),
            "mean_abs_edge": 0.5 * (abs(train_edge) + abs(test_edge)),
        }
    return dict(
        sorted(
            robust.items(),
            key=lambda item: (
                item[1]["min_count"],
                item[1]["mean_abs_edge"],
                item[1]["retention_ratio"],
            ),
            reverse=True,
        )
    )


def main() -> None:
    args = parse_args()
    trader = Trader()
    overall_raw: DefaultDict[str, Dict[str, float]] = defaultdict(empty_stats)
    per_round_raw: DefaultDict[str, DefaultDict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(empty_stats))

    for round_root_str in args.round_roots:
        round_root = Path(round_root_str)
        round_name = round_root.name
        for price_path in sorted(round_root.glob("prices*.csv")):
            rows = load_rows(price_path)
            snapshots: List[Optional[object]] = [None] * len(rows)
            mids: List[float] = [0.0] * len(rows)
            for index, row in enumerate(rows):
                snapshot = trader.build_snapshot(INTARIAN_PEPPER_ROOT, build_order_depth(row))
                snapshots[index] = snapshot
                mids[index] = snapshot.mid if snapshot is not None else 0.0

            for index, snapshot in enumerate(snapshots):
                if snapshot is None:
                    continue
                markouts: Dict[str, float] = {}
                for horizon, step in HORIZONS.items():
                    future_index = min(index + step, len(mids) - 1)
                    markouts[horizon] = mids[future_index] - snapshot.mid

                for label, direction in state_labels(snapshot, trader, args.sign_epsilon):
                    key = f"{INTARIAN_PEPPER_ROOT}|{label}"
                    signed_markouts = {h: direction * value for h, value in markouts.items()}
                    update_stats(overall_raw[key], signed_markouts)
                    update_stats(per_round_raw[round_name][key], signed_markouts)

    overall = {state: finalize_stats(stats) for state, stats in sorted(overall_raw.items())}
    per_round = {
        round_name: {state: finalize_stats(stats) for state, stats in sorted(state_map.items())}
        for round_name, state_map in sorted(per_round_raw.items())
    }
    robust = summarize_train_test(
        per_round,
        args.selection_horizon,
        args.min_count,
        args.min_test_count,
        args.sign_epsilon,
    )

    output = {
        "metadata": {
            "round_roots": [str(Path(root)) for root in args.round_roots],
            "selection_horizon": args.selection_horizon,
            "min_count": args.min_count,
            "min_test_count": args.min_test_count,
            "sign_epsilon": args.sign_epsilon,
        },
        "overall": overall,
        "per_round": per_round,
        "robust_states": robust,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote Pepper localized signal report to {args.output}")


if __name__ == "__main__":
    main()
