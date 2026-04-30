import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from proxy_replay_compare import run_proxy_replay
from replay_utils import (
    ASH_COATED_OSMIUM,
    INTARIAN_PEPPER_ROOT,
    PRODUCTS,
    build_timeline,
    load_trader_class,
    summarize_values,
)

CANDIDATES = {
    "anchor_trusted_state_brake": ROOT / "candidates" / "anchor_trusted_state_brake.py",
    "osmium_anchor_no_pressure": ROOT / "candidates" / "osmium_anchor_no_pressure.py",
    "pepper_trusted_state_brake": ROOT / "candidates" / "pepper_trusted_state_brake.py",
    "osmium_anchor_wide_passive_micro": ROOT / "candidates" / "osmium_anchor_wide_passive_micro.py",
    "osmium_anchor_wide_passive_micro_core": ROOT / "candidates" / "osmium_anchor_wide_passive_micro_core.py",
    "osmium_wide_passive_micro_trusted": ROOT / "candidates" / "osmium_wide_passive_micro_trusted.py",
    "osmium_wide_passive_micro_trusted_take_lite": ROOT / "candidates" / "osmium_wide_passive_micro_trusted_take_lite.py",
    "osmium_anchor_wide_take_brake": ROOT / "candidates" / "osmium_anchor_wide_take_brake.py",
    "osmium_stable_passive_lean_clip": ROOT / "candidates" / "osmium_stable_passive_lean_clip.py",
    "osmium_stable_passive_lean_one_sided_brake": ROOT / "candidates" / "osmium_stable_passive_lean_one_sided_brake.py",
    "osmium_stable_taker_clip": ROOT / "candidates" / "osmium_stable_taker_clip.py",
    "osmium_stable_subagent": ROOT / "algorithm_osmium_stable_challenger.py",
}

ROUND_ROOTS = {
    "ROUND_1": ROOT / "ROUND_1",
    "ROUND_2": ROOT / "ROUND_2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-round broad basket audit with product-level open/close decomposition.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument("--candidate-labels", nargs="*", default=list(CANDIDATES))
    parser.add_argument("--rounds", nargs="+", default=["ROUND_1", "ROUND_2"])
    parser.add_argument("--profiles", nargs="+", default=["iid", "sticky"])
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--budget-seconds", type=float, default=480.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "broader_basket_report.json",
    )
    return parser.parse_args()


def build_timeline_cache(round_names: List[str], profiles: List[str], seeds: int, mask_prob: float) -> Dict[str, Dict[str, List[List[Dict]]]]:
    cache: Dict[str, Dict[str, List[List[Dict]]]] = {}
    for round_name in round_names:
        prices_root = ROUND_ROOTS[round_name]
        cache[round_name] = {}
        for profile in profiles:
            cache[round_name][profile] = [build_timeline(prices_root, mask_prob, seed, profile) for seed in range(seeds)]
    return cache


def product_decomposition(prefix: str, delta_summary: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    product = INTARIAN_PEPPER_ROOT if prefix == "pepper" else ASH_COATED_OSMIUM
    return {
        "median_pnl_delta": delta_summary[f"{product}_pnl"]["median"],
        "q1_pnl_delta": delta_summary[f"{product}_pnl"]["q1_like"],
        "median_open_markout_delta": delta_summary[f"{product}_open_markout_pnl"]["median"],
        "median_close_markout_delta": delta_summary[f"{product}_close_markout_pnl"]["median"],
        "median_close_realized_delta": delta_summary[f"{product}_close_realized_pnl"]["median"],
        "median_carry_delta": delta_summary[f"{product}_inventory_carry_pnl"]["median"],
        "median_forced_exit_delta": delta_summary[f"{product}_forced_exit_pnl"]["median"],
        "median_open_qty_delta": delta_summary[f"{product}_open_qty"]["median"],
        "median_close_qty_delta": delta_summary[f"{product}_close_qty"]["median"],
    }


def lane_verdict(lane: Dict[str, object]) -> str:
    pepper = lane["pepper"]
    osmium = lane["osmium"]
    total = lane["median_total_pnl_delta"]
    q1 = lane["q1_total_pnl_delta"]
    if total > 0 and q1 >= 0 and pepper["median_pnl_delta"] >= 0 and osmium["median_pnl_delta"] > 0:
        return "robust_positive"
    if total > 0 and osmium["median_pnl_delta"] > 0 and pepper["median_pnl_delta"] > -150:
        return "mixed_positive"
    return "reject_local"


def aggregate_candidate(lanes: List[Dict[str, object]]) -> Dict[str, object]:
    total_medians = [lane["median_total_pnl_delta"] for lane in lanes]
    q1_medians = [lane["q1_total_pnl_delta"] for lane in lanes]
    dd_medians = [lane["median_max_drawdown_delta"] for lane in lanes]
    pepper_medians = [lane["pepper"]["median_pnl_delta"] for lane in lanes]
    osmium_medians = [lane["osmium"]["median_pnl_delta"] for lane in lanes]
    pepper_carry = [lane["pepper"]["median_carry_delta"] for lane in lanes]
    osmium_carry = [lane["osmium"]["median_carry_delta"] for lane in lanes]
    osmium_close_realized = [lane["osmium"]["median_close_realized_delta"] for lane in lanes]
    osmium_open_markout = [lane["osmium"]["median_open_markout_delta"] for lane in lanes]
    lane_verdicts = [lane["lane_verdict"] for lane in lanes]
    signal_total = (sum(osmium_open_markout) / max(len(osmium_open_markout), 1)) + (
        sum(osmium_close_realized) / max(len(osmium_close_realized), 1)
    )
    mean_osmium_carry = sum(osmium_carry) / max(len(osmium_carry), 1)
    return {
        "worst_lane_total_pnl_delta": min(total_medians),
        "worst_lane_q1_total_pnl_delta": min(q1_medians),
        "worst_lane_max_drawdown_delta": max(dd_medians),
        "worst_lane_pepper_pnl_delta": min(pepper_medians),
        "worst_lane_osmium_pnl_delta": min(osmium_medians),
        "mean_total_pnl_delta": sum(total_medians) / max(len(total_medians), 1),
        "mean_pepper_pnl_delta": sum(pepper_medians) / max(len(pepper_medians), 1),
        "mean_osmium_pnl_delta": sum(osmium_medians) / max(len(osmium_medians), 1),
        "mean_pepper_carry_delta": sum(pepper_carry) / max(len(pepper_carry), 1),
        "mean_osmium_carry_delta": mean_osmium_carry,
        "mean_osmium_open_markout_delta": sum(osmium_open_markout) / max(len(osmium_open_markout), 1),
        "mean_osmium_close_realized_delta": sum(osmium_close_realized) / max(len(osmium_close_realized), 1),
        "osmium_signal_total": signal_total,
        "osmium_carry_burden": abs(mean_osmium_carry) / max(1.0, abs(signal_total)),
        "robust_positive_lane_count": sum(1 for verdict in lane_verdicts if verdict == "robust_positive"),
        "mixed_positive_lane_count": sum(1 for verdict in lane_verdicts if verdict == "mixed_positive"),
        "reject_lane_count": sum(1 for verdict in lane_verdicts if verdict == "reject_local"),
    }


def candidate_recommendation(summary: Dict[str, object]) -> str:
    lane_count = summary["robust_positive_lane_count"] + summary["mixed_positive_lane_count"] + summary["reject_lane_count"]
    all_robust = summary["robust_positive_lane_count"] == lane_count and summary["reject_lane_count"] == 0
    official_like_veto_pass = (
        summary["worst_lane_q1_total_pnl_delta"] >= 0
        and summary["worst_lane_pepper_pnl_delta"] >= 0
        and summary["worst_lane_max_drawdown_delta"] <= 100
        and summary["osmium_carry_burden"] <= 2.0
    )
    if (
        all_robust
        and summary["worst_lane_total_pnl_delta"] >= 0
        and summary["worst_lane_osmium_pnl_delta"] > 0
        and official_like_veto_pass
    ):
        return "advance_local"
    if (
        all_robust
        and summary["mean_osmium_pnl_delta"] > 0
        and summary["mean_total_pnl_delta"] >= 0
        and summary["worst_lane_pepper_pnl_delta"] > -150
    ):
        return "needs_human_review"
    return "hold"


def main() -> None:
    args = parse_args()
    start_time = time.perf_counter()
    selected = [label for label in args.candidate_labels if label in CANDIDATES]
    if not selected:
        raise ValueError("No valid candidate labels selected.")

    timeline_cache = build_timeline_cache(args.rounds, args.profiles, args.seeds, args.mask_prob)
    baseline_cls = load_trader_class(args.baseline, "broader_basket_baseline")
    baseline_runs: Dict[Tuple[str, str, int], Dict] = {}
    for round_name in args.rounds:
        for profile in args.profiles:
            for seed, timeline in enumerate(timeline_cache[round_name][profile]):
                baseline_runs[(round_name, profile, seed)] = run_proxy_replay(baseline_cls, timeline, args.queue_share)

    candidate_reports: List[Dict[str, object]] = []
    for label in selected:
        elapsed = time.perf_counter() - start_time
        if elapsed > args.budget_seconds:
            break

        challenger_cls = load_trader_class(CANDIDATES[label], f"broader_basket_{label}")
        lane_reports: List[Dict[str, object]] = []
        for round_name in args.rounds:
            for profile in args.profiles:
                lane_deltas: Dict[str, List[float]] = {}
                for product in PRODUCTS:
                    lane_deltas[f"{product}_pnl"] = []
                    lane_deltas[f"{product}_inventory_carry_pnl"] = []
                    lane_deltas[f"{product}_forced_exit_pnl"] = []
                    lane_deltas[f"{product}_open_markout_pnl"] = []
                    lane_deltas[f"{product}_close_markout_pnl"] = []
                    lane_deltas[f"{product}_close_realized_pnl"] = []
                    lane_deltas[f"{product}_open_qty"] = []
                    lane_deltas[f"{product}_close_qty"] = []
                lane_deltas["total_pnl"] = []
                lane_deltas["max_drawdown"] = []

                for seed, timeline in enumerate(timeline_cache[round_name][profile]):
                    baseline_result = baseline_runs[(round_name, profile, seed)]
                    challenger_result = run_proxy_replay(challenger_cls, timeline, args.queue_share)
                    lane_deltas["total_pnl"].append(
                        challenger_result["final_total_pnl"] - baseline_result["final_total_pnl"]
                    )
                    lane_deltas["max_drawdown"].append(
                        challenger_result["max_drawdown"] - baseline_result["max_drawdown"]
                    )
                    for product in PRODUCTS:
                        lane_deltas[f"{product}_pnl"].append(
                            challenger_result["final_product_pnl"][product] - baseline_result["final_product_pnl"][product]
                        )
                        lane_deltas[f"{product}_inventory_carry_pnl"].append(
                            challenger_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
                            - baseline_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
                        )
                        lane_deltas[f"{product}_forced_exit_pnl"].append(
                            challenger_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
                            - baseline_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
                        )
                        lane_deltas[f"{product}_open_markout_pnl"].append(
                            challenger_result["edge_stats"].get(f"{product}_open_markout_pnl", 0.0)
                            - baseline_result["edge_stats"].get(f"{product}_open_markout_pnl", 0.0)
                        )
                        lane_deltas[f"{product}_close_markout_pnl"].append(
                            challenger_result["edge_stats"].get(f"{product}_close_markout_pnl", 0.0)
                            - baseline_result["edge_stats"].get(f"{product}_close_markout_pnl", 0.0)
                        )
                        lane_deltas[f"{product}_close_realized_pnl"].append(
                            challenger_result["edge_stats"].get(f"{product}_close_realized_pnl", 0.0)
                            - baseline_result["edge_stats"].get(f"{product}_close_realized_pnl", 0.0)
                        )
                        lane_deltas[f"{product}_open_qty"].append(
                            challenger_result["fill_stats"].get(f"{product}_open_qty", 0.0)
                            - baseline_result["fill_stats"].get(f"{product}_open_qty", 0.0)
                        )
                        lane_deltas[f"{product}_close_qty"].append(
                            challenger_result["fill_stats"].get(f"{product}_close_qty", 0.0)
                            - baseline_result["fill_stats"].get(f"{product}_close_qty", 0.0)
                        )

                delta_summary = {key: summarize_values(values) for key, values in sorted(lane_deltas.items())}
                lane_report = {
                    "round": round_name,
                    "profile": profile,
                    "median_total_pnl_delta": delta_summary["total_pnl"]["median"],
                    "q1_total_pnl_delta": delta_summary["total_pnl"]["q1_like"],
                    "median_max_drawdown_delta": delta_summary["max_drawdown"]["median"],
                    "pepper": product_decomposition("pepper", delta_summary),
                    "osmium": product_decomposition("osmium", delta_summary),
                }
                lane_report["lane_verdict"] = lane_verdict(lane_report)
                lane_reports.append(lane_report)

        summary = aggregate_candidate(lane_reports)
        recommendation = candidate_recommendation(summary)
        candidate_reports.append(
            {
                "label": label,
                "path": str(CANDIDATES[label]),
                "summary": summary,
                "recommendation": recommendation,
                "lanes": lane_reports,
            }
        )

    candidate_reports.sort(
        key=lambda row: (
            0 if row["recommendation"] == "advance_local" else 1 if row["recommendation"] == "needs_human_review" else 2,
            -row["summary"]["worst_lane_total_pnl_delta"],
            -row["summary"]["mean_osmium_pnl_delta"],
        )
    )

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "rounds": args.rounds,
            "profiles": args.profiles,
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "budget_seconds": args.budget_seconds,
            "elapsed_seconds": time.perf_counter() - start_time,
            "selected_candidates": selected,
        },
        "candidate_reports": candidate_reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote broader basket report to {args.output}")


if __name__ == "__main__":
    main()
