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

from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, Trader
from datamodel import OrderDepth

PRODUCTS = [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM]
HORIZONS = {"m1": 1, "m3": 3, "m5": 5}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cross-round state robustness report over ROUND_1 and ROUND_2.")
    parser.add_argument(
        "--round-roots",
        nargs="+",
        default=[str(ROOT / "ROUND_1"), str(ROOT / "ROUND_2")],
        help="Round folders to include, e.g. ROUND_1 ROUND_2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "cross_round_signal_report.json",
    )
    parser.add_argument("--selection-horizon", choices=list(HORIZONS), default="m3")
    parser.add_argument("--min-train-count", type=int, default=20)
    parser.add_argument("--min-test-count", type=int, default=5)
    parser.add_argument("--min-abs-train-edge", type=float, default=0.10)
    parser.add_argument("--sign-epsilon", type=float, default=0.10)
    parser.add_argument("--include-self-cells", action="store_true")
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


def load_rows(price_path: Path) -> Dict[str, List[Dict[str, str]]]:
    grouped: DefaultDict[str, List[Dict[str, str]]] = defaultdict(list)
    with price_path.open() as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            grouped[row["product"]].append(row)
    return grouped


def sign(value: float, epsilon: float = 0.10) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def normalize_state_label(product: str, label: str) -> str:
    return f"{product}|{label}"


def candidate_states(snapshot, trader: Trader) -> List[Tuple[str, int]]:
    states: List[Tuple[str, int]] = []
    if snapshot.one_sided == 1:
        states.append(("one_sided_bid", 1))
    elif snapshot.one_sided == -1:
        states.append(("one_sided_ask", -1))

    if snapshot.one_sided == 0:
        micro_offset = snapshot.microprice - snapshot.mid
        wall_offset = snapshot.wall_mid - snapshot.mid
        imbalance = snapshot.depth_imbalance
        residual = snapshot.residual_imbalance

        micro_sign = sign(micro_offset, 0.25)
        wall_sign = sign(wall_offset, 0.25)
        imbalance_sign = sign(imbalance, 0.15)
        residual_sign = sign(residual, 0.15)

        if micro_sign > 0:
            states.append(("micro_up", 1))
        elif micro_sign < 0:
            states.append(("micro_down", -1))

        if wall_sign > 0:
            states.append(("wall_up", 1))
        elif wall_sign < 0:
            states.append(("wall_down", -1))

        if imbalance_sign > 0:
            states.append(("imbalance_pos", 1))
        elif imbalance_sign < 0:
            states.append(("imbalance_neg", -1))

        if residual_sign > 0:
            states.append(("residual_pos", 1))
        elif residual_sign < 0:
            states.append(("residual_neg", -1))

        if micro_sign != 0 and wall_sign != 0 and micro_sign == -wall_sign:
            if micro_sign > 0:
                states.append(("disagreement_bull", 1))
            else:
                states.append(("disagreement_bear", -1))

        if snapshot.spread <= 14.0 and micro_sign != 0 and micro_sign == imbalance_sign:
            if micro_sign > 0:
                states.append(("micro_imbalance_align_bull", 1))
            else:
                states.append(("micro_imbalance_align_bear", -1))
    return states


def empty_stats() -> Dict[str, float]:
    return defaultdict(float)


def update_stats(stats: Dict[str, float], signed_markouts: Dict[str, float]) -> None:
    stats["count"] += 1
    for horizon, value in signed_markouts.items():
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


def finalize_nested(raw: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, Dict[str, float]]]:
    return {
        outer: {inner: finalize_stats(stats) for inner, stats in sorted(inner_map.items())}
        for outer, inner_map in sorted(raw.items())
    }


def consistency_summary(overall: Dict[str, Dict[str, float]], per_round: Dict[str, Dict[str, Dict[str, float]]]) -> Dict[str, Dict[str, object]]:
    summary: Dict[str, Dict[str, object]] = {}
    round_names = sorted(per_round)
    for state_key, overall_stats in overall.items():
        count = overall_stats.get("count", 0)
        if count < 20:
            continue
        round_signs: Dict[str, int] = {}
        for round_name in round_names:
            stats = per_round.get(round_name, {}).get(state_key)
            if not stats or stats.get("count", 0) < 5:
                continue
            round_signs[round_name] = sign(stats.get("m3", 0.0), 0.10)
        non_zero_signs = [value for value in round_signs.values() if value != 0]
        if not non_zero_signs:
            continue
        consistent = len(set(non_zero_signs)) == 1
        summary[state_key] = {
            "overall_count": count,
            "overall_m3": overall_stats.get("m3", 0.0),
            "round_signs": round_signs,
            "consistent_direction": consistent,
            "direction": non_zero_signs[0] if consistent else 0,
        }
    return summary


def train_weight(count: int) -> float:
    return min(max(count, 0) / 200.0, 1.0)


def select_train_states(
    round_stats: Dict[str, Dict[str, float]],
    horizon: str,
    min_train_count: int,
    min_abs_train_edge: float,
    sign_epsilon: float,
) -> List[Tuple[str, Dict[str, float], int]]:
    selected: List[Tuple[str, Dict[str, float], int]] = []
    for state_key, stats in sorted(round_stats.items()):
        edge = stats.get(horizon, 0.0)
        direction = sign(edge, sign_epsilon)
        if stats.get("count", 0) < min_train_count or abs(edge) < min_abs_train_edge or direction == 0:
            continue
        selected.append((state_key, stats, direction))
    return selected


def generalization_row(
    state_key: str,
    train_stats: Dict[str, float],
    test_stats: Optional[Dict[str, float]],
    train_direction: int,
    horizon: str,
    min_test_count: int,
    sign_epsilon: float,
) -> Dict[str, object]:
    row = {
        "state": state_key,
        "train": {
            **train_stats,
            "direction": train_direction,
        },
        "test": None,
        "generalization": {
            "status": "missing_in_test",
            "same_direction": False,
            "retention_ratio": 0.0,
            "oriented_test_edge": 0.0,
        },
    }

    if not test_stats or test_stats.get("count", 0) < min_test_count:
        return row

    test_edge = test_stats.get(horizon, 0.0)
    test_direction = sign(test_edge, sign_epsilon)
    oriented_test_edge = train_direction * test_edge
    same_direction = test_direction == train_direction and test_direction != 0
    retention_ratio = oriented_test_edge / abs(train_stats.get(horizon, 0.0)) if train_stats.get(horizon, 0.0) else 0.0
    if test_direction == 0:
        status = "flat_in_test"
    elif same_direction:
        status = "same_direction"
    else:
        status = "flip_direction"

    row["test"] = {
        **test_stats,
        "direction": test_direction,
    }
    row["generalization"] = {
        "status": status,
        "same_direction": same_direction,
        "retention_ratio": retention_ratio,
        "oriented_test_edge": oriented_test_edge,
    }
    return row


def build_train_test_matrix(
    per_round: Dict[str, Dict[str, Dict[str, float]]],
    selection_horizon: str,
    min_train_count: int,
    min_test_count: int,
    min_abs_train_edge: float,
    sign_epsilon: float,
    include_self_cells: bool,
) -> Dict[str, Dict[str, Dict[str, object]]]:
    round_names = sorted(per_round)
    matrix: Dict[str, Dict[str, Dict[str, object]]] = {}

    for train_round in round_names:
        selected_states = select_train_states(
            per_round.get(train_round, {}),
            selection_horizon,
            min_train_count,
            min_abs_train_edge,
            sign_epsilon,
        )
        matrix[train_round] = {}
        for test_round in round_names:
            if train_round == test_round and not include_self_cells:
                continue

            rows: List[Dict[str, object]] = []
            counts = {
                "selected_states": len(selected_states),
                "tested_states": 0,
                "same_direction": 0,
                "flip_direction": 0,
                "flat_in_test": 0,
                "missing_in_test": 0,
            }
            weighted_train_edge = 0.0
            weighted_test_edge = 0.0

            for state_key, train_stats, train_direction in selected_states:
                row = generalization_row(
                    state_key,
                    train_stats,
                    per_round.get(test_round, {}).get(state_key),
                    train_direction,
                    selection_horizon,
                    min_test_count,
                    sign_epsilon,
                )
                rows.append(row)
                status = row["generalization"]["status"]
                counts[status] += 1
                if status != "missing_in_test":
                    counts["tested_states"] += 1
                    weight = train_weight(int(train_stats.get("count", 0)))
                    weighted_train_edge += weight * abs(train_stats.get(selection_horizon, 0.0))
                    weighted_test_edge += weight * row["generalization"]["oriented_test_edge"]

            sign_agreement_rate = (
                counts["same_direction"] / counts["tested_states"] if counts["tested_states"] else 0.0
            )
            retention_ratio = weighted_test_edge / weighted_train_edge if weighted_train_edge > 0 else 0.0
            sorted_rows = sorted(rows, key=lambda item: item["generalization"]["oriented_test_edge"], reverse=True)
            matrix[train_round][test_round] = {
                "counts": counts,
                "weighted_metrics": {
                    "train_edge": weighted_train_edge,
                    "test_edge": weighted_test_edge,
                    "retention_ratio": retention_ratio,
                    "sign_agreement_rate": sign_agreement_rate,
                },
                "gates": {
                    "directional_consistency_pass": counts["tested_states"] > 0 and sign_agreement_rate >= 0.75,
                    "retention_pass": retention_ratio > 0.0,
                },
                "selected_states": rows,
                "top_successes": sorted_rows[:8],
                "top_failures": list(reversed(sorted_rows[-8:])),
            }

    return matrix


def bidirectional_robust_states(
    train_test_matrix: Dict[str, Dict[str, Dict[str, object]]],
    selection_horizon: str,
) -> Dict[str, Dict[str, object]]:
    round_names = sorted(train_test_matrix)
    if len(round_names) != 2:
        return {}

    first, second = round_names
    forward = train_test_matrix.get(first, {}).get(second, {}).get("selected_states", [])
    backward = train_test_matrix.get(second, {}).get(first, {}).get("selected_states", [])
    forward_by_state = {row["state"]: row for row in forward}
    backward_by_state = {row["state"]: row for row in backward}

    robust: Dict[str, Dict[str, object]] = {}
    for state_key in sorted(set(forward_by_state) & set(backward_by_state)):
        fwd = forward_by_state[state_key]
        rev = backward_by_state[state_key]
        if not fwd["generalization"]["same_direction"] or not rev["generalization"]["same_direction"]:
            continue
        robust[state_key] = {
            "selection_horizon": selection_horizon,
            "forward": {
                "train_round": first,
                "test_round": second,
                "train_edge": fwd["train"][selection_horizon],
                "test_edge": fwd["test"][selection_horizon] if fwd["test"] else 0.0,
                "retention_ratio": fwd["generalization"]["retention_ratio"],
            },
            "reverse": {
                "train_round": second,
                "test_round": first,
                "train_edge": rev["train"][selection_horizon],
                "test_edge": rev["test"][selection_horizon] if rev["test"] else 0.0,
                "retention_ratio": rev["generalization"]["retention_ratio"],
            },
        }
    return robust


def main() -> None:
    args = parse_args()
    trader = Trader()
    overall_stats: DefaultDict[str, Dict[str, float]] = defaultdict(empty_stats)
    per_round_stats: DefaultDict[str, DefaultDict[str, Dict[str, float]]] = defaultdict(lambda: defaultdict(empty_stats))
    metadata_rounds: Dict[str, List[str]] = {}

    for round_root_str in args.round_roots:
        round_root = Path(round_root_str)
        round_name = round_root.name
        price_files = sorted(round_root.glob("prices_*.csv"))
        metadata_rounds[round_name] = [path.name for path in price_files]
        for price_path in price_files:
            rows_by_product = load_rows(price_path)
            for product in PRODUCTS:
                rows = rows_by_product.get(product, [])
                snapshots: List[Tuple[int, object]] = []
                for row in rows:
                    depth = build_order_depth(row)
                    snapshot = trader.build_snapshot(product, depth)
                    if snapshot is None:
                        continue
                    snapshots.append((int(row["timestamp"]), snapshot))

                for index, (_, snapshot) in enumerate(snapshots):
                    future_values: Dict[str, float] = {}
                    usable = True
                    for horizon, steps in HORIZONS.items():
                        future_index = index + steps
                        if future_index >= len(snapshots):
                            usable = False
                            break
                        future_values[horizon] = snapshots[future_index][1].mid - snapshot.mid
                    if not usable:
                        continue

                    for state_label, direction in candidate_states(snapshot, trader):
                        state_key = normalize_state_label(product, state_label)
                        signed_markouts = {horizon: direction * value for horizon, value in future_values.items()}
                        update_stats(overall_stats[state_key], signed_markouts)
                        update_stats(per_round_stats[round_name][state_key], signed_markouts)

    overall_final = {key: finalize_stats(stats) for key, stats in sorted(overall_stats.items())}
    per_round_final = finalize_nested(per_round_stats)
    consistency = consistency_summary(overall_final, per_round_final)
    train_test_matrix = build_train_test_matrix(
        per_round_final,
        args.selection_horizon,
        args.min_train_count,
        args.min_test_count,
        args.min_abs_train_edge,
        args.sign_epsilon,
        args.include_self_cells,
    )
    robust_matrix_states = bidirectional_robust_states(train_test_matrix, args.selection_horizon)

    robust_states = {
        key: value
        for key, value in sorted(consistency.items(), key=lambda item: (not item[1]["consistent_direction"], -item[1]["overall_count"]))
        if value["consistent_direction"]
    }
    unstable_states = {
        key: value
        for key, value in sorted(consistency.items(), key=lambda item: -item[1]["overall_count"])
        if not value["consistent_direction"]
    }

    output = {
        "metadata": {
            "rounds": metadata_rounds,
            "horizons": list(HORIZONS),
            "selection_horizon": args.selection_horizon,
            "selection_rules": {
                "min_train_count": args.min_train_count,
                "min_test_count": args.min_test_count,
                "min_abs_train_edge": args.min_abs_train_edge,
                "sign_epsilon": args.sign_epsilon,
                "include_self_cells": args.include_self_cells,
            },
        },
        "overall": overall_final,
        "per_round": per_round_final,
        "consistency": consistency,
        "robust_states": robust_states,
        "unstable_states": unstable_states,
        "train_test_matrix": train_test_matrix,
        "bidirectional_robust_states": robust_matrix_states,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote cross-round signal report to {args.output}")


if __name__ == "__main__":
    main()
