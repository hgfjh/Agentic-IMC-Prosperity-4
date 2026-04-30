import argparse
import csv
import json
import statistics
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Challenge cross-round assumptions with raw mechanics and signal transport.")
    parser.add_argument(
        "--round-roots",
        nargs="+",
        default=[str(ROOT / "ROUND_1"), str(ROOT / "ROUND_2")],
    )
    parser.add_argument(
        "--cross-round-report",
        type=Path,
        default=ROOT / "tasks" / "generated" / "cross_round_signal_report.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "round_regime_challenge_report.json",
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


def normalize(counter: Dict[str, float]) -> Dict[str, float]:
    total = sum(counter.values())
    if total <= 0.0:
        return {key: 0.0 for key in sorted(counter)}
    return {key: counter[key] / total for key in sorted(counter)}


def l1_distance(left: Dict[str, float], right: Dict[str, float]) -> float:
    keys = set(left) | set(right)
    return sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)


def sign(value: float, epsilon: float = 0.10) -> int:
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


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
    }


def load_rows(price_path: Path) -> Dict[str, List[Dict[str, str]]]:
    grouped: DefaultDict[str, List[Dict[str, str]]] = defaultdict(list)
    with price_path.open() as handle:
        reader = csv.DictReader(handle, delimiter=";")
        for row in reader:
            if row["product"] in PRODUCTS:
                grouped[row["product"]].append(row)
    return grouped


def mechanics_summary(round_roots: List[str]) -> Dict[str, Dict[str, object]]:
    trader = Trader()
    round_product: DefaultDict[str, DefaultDict[str, Dict[str, object]]] = defaultdict(
        lambda: defaultdict(
            lambda: {
                "steps": 0,
                "bucket_counts": defaultdict(float),
                "spread_counts": defaultdict(float),
                "bid_level_counts": defaultdict(float),
                "ask_level_counts": defaultdict(float),
                "abs_mid_change": [],
                "transition_counts": defaultdict(float),
            }
        )
    )

    for round_root_str in round_roots:
        round_root = Path(round_root_str)
        round_name = round_root.name
        for price_path in sorted(round_root.glob("prices*.csv")):
            grouped = load_rows(price_path)
            for product, rows in grouped.items():
                store = round_product[round_name][product]
                snapshots = []
                for row in rows:
                    depth = build_order_depth(row)
                    snapshot = trader.build_snapshot(product, depth)
                    snapshots.append(snapshot)

                    store["steps"] += 1
                    bids = trader.sorted_bids(depth)[:3]
                    asks = trader.sorted_asks(depth)[:3]
                    store["bid_level_counts"][str(len(bids))] += 1
                    store["ask_level_counts"][str(len(asks))] += 1

                    if snapshot is None:
                        store["bucket_counts"]["empty"] += 1
                        store["spread_counts"]["empty"] += 1
                        continue

                    if snapshot.one_sided != 0:
                        store["bucket_counts"]["one_sided"] += 1
                        store["spread_counts"]["one_sided"] += 1
                    else:
                        store["bucket_counts"]["two_sided"] += 1
                        store["spread_counts"][trader.spread_bucket(snapshot.spread)] += 1

                prev_snapshot = None
                for snapshot in snapshots:
                    if snapshot is None:
                        prev_snapshot = None
                        continue
                    if prev_snapshot is not None:
                        store["abs_mid_change"].append(abs(snapshot.mid - prev_snapshot.mid))
                        if prev_snapshot.one_sided != 0:
                            if snapshot.one_sided == prev_snapshot.one_sided:
                                store["transition_counts"]["one_sided_same"] += 1
                            elif snapshot.one_sided == -prev_snapshot.one_sided:
                                store["transition_counts"]["one_sided_flip"] += 1
                            elif snapshot.one_sided == 0:
                                store["transition_counts"]["one_sided_to_two_sided"] += 1
                            store["transition_counts"]["one_sided_total"] += 1
                    prev_snapshot = snapshot

    output: Dict[str, Dict[str, object]] = {}
    for round_name, per_product in sorted(round_product.items()):
        output[round_name] = {}
        for product, store in sorted(per_product.items()):
            transition_total = store["transition_counts"].get("one_sided_total", 0.0)
            output[round_name][product] = {
                "steps": int(store["steps"]),
                "bucket_rates": normalize(store["bucket_counts"]),
                "spread_rates": normalize(store["spread_counts"]),
                "bid_level_rates": normalize(store["bid_level_counts"]),
                "ask_level_rates": normalize(store["ask_level_counts"]),
                "abs_mid_change": summarize(store["abs_mid_change"]),
                "one_sided_transition_rates": {
                    "same": store["transition_counts"].get("one_sided_same", 0.0) / transition_total if transition_total else 0.0,
                    "flip": store["transition_counts"].get("one_sided_flip", 0.0) / transition_total if transition_total else 0.0,
                    "to_two_sided": store["transition_counts"].get("one_sided_to_two_sided", 0.0) / transition_total if transition_total else 0.0,
                },
            }
    return output


def mechanics_distance(mechanics: Dict[str, Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    round_names = sorted(mechanics)
    if len(round_names) < 2:
        return {}
    left, right = round_names[0], round_names[1]
    output: Dict[str, Dict[str, float]] = {}
    for product in PRODUCTS:
        left_stats = mechanics[left][product]
        right_stats = mechanics[right][product]
        output[product] = {
            "bucket_l1": l1_distance(left_stats["bucket_rates"], right_stats["bucket_rates"]),
            "spread_l1": l1_distance(left_stats["spread_rates"], right_stats["spread_rates"]),
            "bid_levels_l1": l1_distance(left_stats["bid_level_rates"], right_stats["bid_level_rates"]),
            "ask_levels_l1": l1_distance(left_stats["ask_level_rates"], right_stats["ask_level_rates"]),
            "mid_change_mean_ratio": (
                right_stats["abs_mid_change"].get("mean", 0.0) / left_stats["abs_mid_change"].get("mean", 1.0)
                if left_stats["abs_mid_change"].get("mean", 0.0) > 0.0
                else 0.0
            ),
        }
        output[product]["total_l1"] = (
            output[product]["bucket_l1"]
            + output[product]["spread_l1"]
            + output[product]["bid_levels_l1"]
            + output[product]["ask_levels_l1"]
        )
    return output


def signal_transport_summary(cross_round_report: Dict[str, object]) -> Dict[str, object]:
    bidirectional = cross_round_report.get("bidirectional_robust_states", {})
    by_product: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    fragile_states: Dict[str, Dict[str, object]] = {}
    stable_states: Dict[str, Dict[str, object]] = {}
    sign_only_states: Dict[str, Dict[str, object]] = {}

    for state_key, summary in bidirectional.items():
        product = state_key.split("|", 1)[0]
        forward = summary.get("forward", {})
        reverse = summary.get("reverse", {})
        forward_edge = forward.get("test_edge", 0.0)
        reverse_edge = reverse.get("test_edge", 0.0)
        forward_train = forward.get("train_edge", 0.0)
        reverse_train = reverse.get("train_edge", 0.0)
        forward_ratio = abs(forward.get("retention_ratio", 0.0))
        reverse_ratio = abs(reverse.get("retention_ratio", 0.0))

        same_sign = sign(forward_edge) == sign(reverse_train) and sign(reverse_edge) == sign(forward_train)
        magnitude_stable = 0.67 <= forward_ratio <= 1.5 and 0.67 <= reverse_ratio <= 1.5

        by_product[product]["count"] += 1
        by_product[product]["same_sign_count"] += 1 if same_sign else 0
        by_product[product]["magnitude_stable_count"] += 1 if magnitude_stable else 0
        by_product[product]["sign_only_count"] += 1 if same_sign and not magnitude_stable else 0
        by_product[product]["avg_forward_ratio_sum"] += forward_ratio
        by_product[product]["avg_reverse_ratio_sum"] += reverse_ratio

        compact = {
            "forward_test_edge": forward_edge,
            "reverse_test_edge": reverse_edge,
            "forward_retention": forward_ratio,
            "reverse_retention": reverse_ratio,
        }
        if same_sign and magnitude_stable:
            stable_states[state_key] = compact
        elif same_sign:
            sign_only_states[state_key] = compact
        else:
            fragile_states[state_key] = compact

    product_output: Dict[str, Dict[str, float]] = {}
    for product, stats in by_product.items():
        count = stats["count"]
        product_output[product] = {
            "count": int(count),
            "same_sign_rate": stats["same_sign_count"] / count if count else 0.0,
            "magnitude_stable_rate": stats["magnitude_stable_count"] / count if count else 0.0,
            "sign_only_rate": stats["sign_only_count"] / count if count else 0.0,
            "avg_forward_retention": stats["avg_forward_ratio_sum"] / count if count else 0.0,
            "avg_reverse_retention": stats["avg_reverse_ratio_sum"] / count if count else 0.0,
        }

    return {
        "by_product": product_output,
        "stable_states": dict(sorted(stable_states.items())),
        "sign_only_states": dict(sorted(sign_only_states.items())),
        "fragile_states": dict(sorted(fragile_states.items())),
    }


def assumption_verdicts(
    mechanics: Dict[str, Dict[str, object]],
    distances: Dict[str, Dict[str, float]],
    transport: Dict[str, object],
    round_names: List[str],
) -> Dict[str, object]:
    verdicts: Dict[str, object] = {}
    round_set = set(round_names)
    observability_shift_present = "ROUND_1" in round_set and "ROUND_2" in round_set
    for product in PRODUCTS:
        product_mech = distances.get(product, {})
        sign_rate = transport.get("by_product", {}).get(product, {}).get("same_sign_rate", 0.0)
        magnitude_rate = transport.get("by_product", {}).get(product, {}).get("magnitude_stable_rate", 0.0)
        total_l1 = product_mech.get("total_l1", 0.0)
        raw_stationary = total_l1 < 0.40
        verdicts[product] = {
            "naive_cross_round_consistency_valid": (
                sign_rate >= 0.80
                and magnitude_rate >= 0.80
                and raw_stationary
                and not observability_shift_present
            ),
            "sign_transfer_valid": sign_rate >= 0.80,
            "magnitude_transfer_valid": magnitude_rate >= 0.80,
            "raw_generated_book_stationary": raw_stationary,
            "test_observability_stationary": not observability_shift_present,
        }

    return {
        "global_flags": {
            "round_names": round_names,
            "observability_shift_present": observability_shift_present,
            "interpretation": (
                "Raw generated books can look stationary while test-time observability differs."
                if observability_shift_present
                else "No explicit spec-level observability shift detected."
            ),
        },
        "product_verdicts": verdicts,
        "framework_recommendation": {
            "use_round1_for": [
                "state-family discovery",
                "sign-direction veto",
                "ranking persistent structural edges",
            ],
            "use_round2_for": [
                "execution design under partial observability",
                "masked-book robustness",
                "official-submit selection",
            ],
            "do_not_require": [
                "same local proxy magnitude across rounds",
                "same candidate verdict across rounds when mechanics shift is large",
                "same state prevalence across rounds",
            ],
            "require_instead": [
                "shared structural state sign where appropriate",
                "localized edge in round-specific execution environment",
                "official confirmation before promoting round2 challenger",
            ],
        },
    }


def main() -> None:
    args = parse_args()
    mechanics = mechanics_summary(args.round_roots)
    distances = mechanics_distance(mechanics)
    cross_round_report = json.loads(args.cross_round_report.read_text())
    transport = signal_transport_summary(cross_round_report)
    verdicts = assumption_verdicts(mechanics, distances, transport, sorted(mechanics))

    output = {
        "metadata": {
            "round_roots": args.round_roots,
            "cross_round_report": str(args.cross_round_report),
        },
        "raw_mechanics": mechanics,
        "mechanics_distances": distances,
        "signal_transport": transport,
        "assumption_verdicts": verdicts,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote round regime challenge report to {args.output}")


if __name__ == "__main__":
    main()
