import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prosperity_research.candidate_registry import round_aware_candidates
from proxy_replay_compare import run_proxy_replay
from replay_utils import (
    ASH_COATED_OSMIUM,
    INTARIAN_PEPPER_ROOT,
    PRODUCTS,
    build_timeline,
    load_trader_class,
    summarize_values,
)

ROUND_ROOTS = {
    "ROUND_1": ROOT / "ROUND_1",
    "ROUND_2": ROOT / "ROUND_2",
}

DEFAULT_PROFILES = {
    "ROUND_1": ["iid", "sticky"],
    "ROUND_2": ["iid", "sticky", "restore_masked"],
}

CANDIDATES = round_aware_candidates()

RECOMMENDATION_RANK = {
    "self_check_pass": 0,
    "portable_upgrade": 1,
    "round2_specialist": 2,
    "needs_human_review": 3,
    "reject_local": 4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run round-aware lane approval across ROUND_1 and ROUND_2.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument("--candidate-labels", nargs="*", default=None)
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--total-budget-seconds", type=float, default=900.0)
    parser.add_argument("--rounds", nargs="*", default=None)
    parser.add_argument("--days", nargs="*", default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "round_aware_lane_approval.json",
    )
    return parser.parse_args()


def same_file_content(path_a: Path, path_b: Path) -> bool:
    return hashlib.sha256(path_a.read_bytes()).hexdigest() == hashlib.sha256(path_b.read_bytes()).hexdigest()


def normalize_round_names(values: Optional[List[str]]) -> List[str]:
    if not values:
        return list(DEFAULT_PROFILES)
    normalized: List[str] = []
    for value in values:
        token = str(value).strip().upper()
        if token in {"1", "ROUND1"}:
            token = "ROUND_1"
        elif token in {"2", "ROUND2"}:
            token = "ROUND_2"
        if token not in ROUND_ROOTS:
            known = ", ".join(sorted(ROUND_ROOTS))
            raise ValueError(f"Unknown round selector '{value}'. Known: {known}")
        if token not in normalized:
            normalized.append(token)
    return normalized


def build_timeline_cache(
    mask_prob: float,
    seeds: int,
    selected_rounds: List[str],
    selected_days: Optional[List[str]],
) -> Dict[str, Dict[str, List[List[Dict]]]]:
    if len(selected_rounds) < 2:
        raise ValueError("Round-aware lane approval requires at least two rounds; use idea-library for single-round scope.")
    cache: Dict[str, Dict[str, List[List[Dict]]]] = {}
    for round_name in selected_rounds:
        profiles = DEFAULT_PROFILES[round_name]
        prices_root = ROUND_ROOTS[round_name]
        cache[round_name] = {}
        for profile in profiles:
            cache[round_name][profile] = [
                build_timeline(prices_root, mask_prob, seed, profile, selected_days=selected_days)
                for seed in range(seeds)
            ]
    return cache


def product_decomposition(product: str, delta_summary: Dict[str, Dict[str, float]]) -> Dict[str, float]:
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
    total = lane["median_total_pnl_delta"]
    q1 = lane["q1_total_pnl_delta"]
    dd = lane["median_max_drawdown_delta"]
    pepper = lane["pepper"]["median_pnl_delta"]
    osmium = lane["osmium"]["median_pnl_delta"]
    if total > 0 and q1 >= 0 and pepper >= 0 and osmium >= 0 and dd <= 75:
        return "robust_positive"
    if total >= 0 and q1 >= -75 and pepper >= -75 and osmium >= 0 and dd <= 125:
        return "mixed_positive"
    return "reject_local"


def aggregate_round(lanes: List[Dict[str, object]]) -> Dict[str, object]:
    total_medians = [lane["median_total_pnl_delta"] for lane in lanes]
    q1_medians = [lane["q1_total_pnl_delta"] for lane in lanes]
    dd_medians = [lane["median_max_drawdown_delta"] for lane in lanes]
    pepper_medians = [lane["pepper"]["median_pnl_delta"] for lane in lanes]
    osmium_medians = [lane["osmium"]["median_pnl_delta"] for lane in lanes]
    osmium_carry = [lane["osmium"]["median_carry_delta"] for lane in lanes]
    osmium_signal = [
        lane["osmium"]["median_open_markout_delta"] + lane["osmium"]["median_close_realized_delta"] for lane in lanes
    ]
    verdicts = [lane["lane_verdict"] for lane in lanes]
    mean_osmium_signal = sum(osmium_signal) / max(len(osmium_signal), 1)
    mean_osmium_carry = sum(osmium_carry) / max(len(osmium_carry), 1)
    return {
        "lane_count": len(lanes),
        "robust_positive_lane_count": sum(verdict == "robust_positive" for verdict in verdicts),
        "mixed_positive_lane_count": sum(verdict == "mixed_positive" for verdict in verdicts),
        "reject_lane_count": sum(verdict == "reject_local" for verdict in verdicts),
        "worst_total_pnl_delta": min(total_medians) if total_medians else 0.0,
        "worst_q1_total_pnl_delta": min(q1_medians) if q1_medians else 0.0,
        "worst_max_drawdown_delta": max(dd_medians) if dd_medians else 0.0,
        "worst_pepper_pnl_delta": min(pepper_medians) if pepper_medians else 0.0,
        "worst_osmium_pnl_delta": min(osmium_medians) if osmium_medians else 0.0,
        "mean_total_pnl_delta": sum(total_medians) / max(len(total_medians), 1),
        "mean_pepper_pnl_delta": sum(pepper_medians) / max(len(pepper_medians), 1),
        "mean_osmium_pnl_delta": sum(osmium_medians) / max(len(osmium_medians), 1),
        "mean_osmium_signal_delta": mean_osmium_signal,
        "mean_osmium_carry_delta": mean_osmium_carry,
        "osmium_carry_burden": abs(mean_osmium_carry) / max(1.0, abs(mean_osmium_signal)),
    }


def summary_is_zero(round_summary: Dict[str, object]) -> bool:
    numeric_keys = [
        "worst_total_pnl_delta",
        "worst_q1_total_pnl_delta",
        "worst_max_drawdown_delta",
        "worst_pepper_pnl_delta",
        "worst_osmium_pnl_delta",
        "mean_total_pnl_delta",
        "mean_pepper_pnl_delta",
        "mean_osmium_pnl_delta",
        "mean_osmium_signal_delta",
        "mean_osmium_carry_delta",
        "osmium_carry_burden",
    ]
    return all(abs(float(round_summary.get(key, 0.0))) <= 1e-9 for key in numeric_keys)


def classify_round_aware(
    baseline_path: Path,
    candidate_path: Path,
    round_summaries: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    round1 = round_summaries.get("ROUND_1", {})
    round2 = round_summaries.get("ROUND_2", {})

    if same_file_content(baseline_path, candidate_path) or (
        round1
        and round2
        and summary_is_zero(round1)
        and summary_is_zero(round2)
    ):
        return {"verdict": "self_check_pass", "reasons": []}

    round2_all_robust = round2.get("robust_positive_lane_count", 0) == round2.get("lane_count", -1)
    round1_all_robust = round1.get("robust_positive_lane_count", 0) == round1.get("lane_count", -1)
    round2_deploy_pass = (
        round2_all_robust
        and round2.get("reject_lane_count", 0) == 0
        and round2.get("worst_total_pnl_delta", -1.0) >= 0.0
        and round2.get("worst_q1_total_pnl_delta", -1.0) >= 0.0
        and round2.get("worst_pepper_pnl_delta", -1.0) >= 0.0
        and round2.get("worst_max_drawdown_delta", 999.0) <= 75.0
    )
    round1_portable_pass = (
        round1_all_robust
        and round1.get("reject_lane_count", 0) == 0
        and round1.get("worst_total_pnl_delta", -1.0) >= 0.0
        and round1.get("worst_q1_total_pnl_delta", -1.0) >= 0.0
        and round1.get("worst_pepper_pnl_delta", -1.0) >= 0.0
        and round1.get("worst_max_drawdown_delta", 999.0) <= 75.0
    )
    round1_specialist_tolerable = (
        round1.get("reject_lane_count", 99) == 0
        and round1.get("worst_total_pnl_delta", -999.0) >= 0.0
        and round1.get("worst_q1_total_pnl_delta", -999.0) >= 0.0
        and round1.get("worst_pepper_pnl_delta", -999.0) >= -25.0
        and round1.get("worst_max_drawdown_delta", 999.0) <= 50.0
    )
    round2_carry_clean = round2.get("osmium_carry_burden", 999.0) <= 0.35
    round1_carry_clean = round1.get("osmium_carry_burden", 999.0) <= 0.25

    reasons: List[str] = []
    if not round2_deploy_pass:
        reasons.append("round2_deployment_not_clean")
    if not round1_portable_pass:
        reasons.append("round1_portability_not_clean")
    if not round1_specialist_tolerable:
        reasons.append("round1_specialist_tolerability_fail")
    if not round2_carry_clean:
        reasons.append("round2_osmium_carry_burden_high")
    if not round1_carry_clean:
        reasons.append("round1_osmium_carry_burden_high")

    if round2_deploy_pass and round1_portable_pass and round1_carry_clean and round2_carry_clean:
        verdict = "portable_upgrade"
    elif round2_deploy_pass and round1_specialist_tolerable and round2_carry_clean:
        verdict = "round2_specialist"
    elif (
        round2.get("reject_lane_count", 99) == 0
        and round2.get("worst_total_pnl_delta", -999.0) >= 0.0
        and round2.get("worst_pepper_pnl_delta", -999.0) >= -25.0
    ):
        verdict = "needs_human_review"
    else:
        verdict = "reject_local"

    return {"verdict": verdict, "reasons": reasons}


def evaluate_candidate(
    label: str,
    path: Path,
    baseline_cls,
    baseline_path: Path,
    baseline_runs: Dict[Tuple[str, str, int], Dict],
    timeline_cache: Dict[str, Dict[str, List[List[Dict]]]],
    queue_share: float,
) -> Dict[str, object]:
    challenger_cls = load_trader_class(path, f"round_aware_{label}")
    lane_reports: List[Dict[str, object]] = []

    for round_name, profile_cache in timeline_cache.items():
        for profile, timelines in profile_cache.items():
            lane_deltas: Dict[str, List[float]] = {
                "total_pnl": [],
                "max_drawdown": [],
            }
            for product in PRODUCTS:
                lane_deltas[f"{product}_pnl"] = []
                lane_deltas[f"{product}_inventory_carry_pnl"] = []
                lane_deltas[f"{product}_forced_exit_pnl"] = []
                lane_deltas[f"{product}_open_markout_pnl"] = []
                lane_deltas[f"{product}_close_markout_pnl"] = []
                lane_deltas[f"{product}_close_realized_pnl"] = []
                lane_deltas[f"{product}_open_qty"] = []
                lane_deltas[f"{product}_close_qty"] = []

            for seed, timeline in enumerate(timelines):
                baseline_result = baseline_runs[(round_name, profile, seed)]
                challenger_result = run_proxy_replay(challenger_cls, timeline, queue_share)
                lane_deltas["total_pnl"].append(challenger_result["final_total_pnl"] - baseline_result["final_total_pnl"])
                lane_deltas["max_drawdown"].append(challenger_result["max_drawdown"] - baseline_result["max_drawdown"])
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
                "pepper": product_decomposition(INTARIAN_PEPPER_ROOT, delta_summary),
                "osmium": product_decomposition(ASH_COATED_OSMIUM, delta_summary),
            }
            lane_report["lane_verdict"] = lane_verdict(lane_report)
            lane_reports.append(lane_report)

    round_summaries = {}
    for round_name in timeline_cache:
        round_lanes = [lane for lane in lane_reports if lane["round"] == round_name]
        round_summaries[round_name] = aggregate_round(round_lanes)

    recommendation = classify_round_aware(baseline_path, path, round_summaries)
    return {
        "label": label,
        "path": str(path),
        "round_summaries": round_summaries,
        "lanes": lane_reports,
        "recommendation": recommendation,
    }


def main() -> None:
    args = parse_args()
    start_time = time.perf_counter()
    requested_labels = args.candidate_labels if args.candidate_labels is not None else list(CANDIDATES)
    selected = [label for label in requested_labels if label in CANDIDATES and CANDIDATES[label].exists()]
    selected_rounds = normalize_round_names(args.rounds)
    timeline_cache = build_timeline_cache(args.mask_prob, args.seeds, selected_rounds, args.days)
    baseline_cls = load_trader_class(args.baseline, "round_aware_baseline")

    baseline_runs: Dict[Tuple[str, str, int], Dict] = {}
    for round_name, profile_cache in timeline_cache.items():
        for profile, timelines in profile_cache.items():
            for seed, timeline in enumerate(timelines):
                baseline_runs[(round_name, profile, seed)] = run_proxy_replay(baseline_cls, timeline, args.queue_share)

    reports: List[Dict[str, object]] = []
    aborted_candidates: List[str] = []
    for label in selected:
        if time.perf_counter() - start_time > args.total_budget_seconds:
            aborted_candidates.extend(item for item in selected if item not in {row["label"] for row in reports})
            break
        reports.append(
            evaluate_candidate(
                label,
                CANDIDATES[label],
                baseline_cls,
                args.baseline,
                baseline_runs,
                timeline_cache,
                args.queue_share,
            )
        )

    reports.sort(
        key=lambda row: (
            RECOMMENDATION_RANK.get(row["recommendation"]["verdict"], 99),
            -row["round_summaries"].get("ROUND_2", {}).get("worst_total_pnl_delta", -999999.0),
            -row["round_summaries"].get("ROUND_2", {}).get("mean_osmium_pnl_delta", -999999.0),
        )
    )

    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "queue_share": args.queue_share,
            "total_budget_seconds": args.total_budget_seconds,
            "elapsed_seconds": time.perf_counter() - start_time,
            "round_profiles": {round_name: DEFAULT_PROFILES[round_name] for round_name in selected_rounds},
            "selected_rounds": selected_rounds,
            "selected_days": list(args.days or []),
            "selected_candidates": selected,
            "aborted_candidates": aborted_candidates,
        },
        "candidate_reports": reports,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote round-aware lane approval to {args.output}")


if __name__ == "__main__":
    main()
