import argparse
import csv
import json
import time
import sys
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datamodel import Observation, OrderDepth, Trade, TradingState
from prosperity_research.candidate_registry import idea_library_candidates
from proxy_bucket_attribution import bucket_diff, finalize_bucket, run_bucket_replay, sorted_bucket_deltas
from proxy_replay_compare import calibrated_proxy_delta, run_proxy_replay
from replay_utils import build_timeline, copy_depth, load_trader_class, price_files_for_root, summarize_values
from run_diversified_offline_approval import aggregate_verdict
from run_offline_approval import classify
from score_challenger import (
    ASH_COATED_OSMIUM,
    INTARIAN_PEPPER_ROOT,
    PRODUCTS,
    accumulate,
    build_order_depth,
    finalize,
    load_trades,
)

CANDIDATES = idea_library_candidates()

VERDICT_RANK = {
    "reject_local": 0,
    "indistinguishable_local": 0,
    "needs_human_review": 1,
    "eligible_for_official_batch": 2,
    "self_check_pass": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cached local approval over a library of candidate algorithms.")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py",
    )
    parser.add_argument("--prices-root", type=Path, default=ROOT / "ROUND_2")
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--restore-seeds", type=int, default=4)
    parser.add_argument("--queue-share", type=float, default=0.50)
    parser.add_argument("--total-budget-seconds", type=float, default=900.0)
    parser.add_argument("--per-candidate-budget-seconds", type=float, default=180.0)
    parser.add_argument("--candidate-labels", nargs="*", default=None)
    parser.add_argument("--days", nargs="*", default=None)
    parser.add_argument(
        "--focus-product",
        choices=[ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT],
        default=ASH_COATED_OSMIUM,
    )
    parser.add_argument("--skip-restore", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "idea_library_summary.json",
    )
    return parser.parse_args()


def load_market_cache(prices_root: Path, selected_days: List[str] | None = None) -> List[Dict]:
    market_days: List[Dict] = []
    price_paths = price_files_for_root(prices_root, selected_days=selected_days)
    for price_path in price_paths:
        trade_path = price_path.with_name(price_path.name.replace("prices_", "trades_"))
        trades = load_trades(trade_path)
        rows_by_timestamp: DefaultDict[int, Dict[str, Dict[str, str]]] = defaultdict(dict)
        with price_path.open() as handle:
            reader = csv.DictReader(handle, delimiter=";")
            for row in reader:
                rows_by_timestamp[int(row["timestamp"])][row["product"]] = row

        entries: List[Dict] = []
        for timestamp in sorted(rows_by_timestamp):
            order_depths: Dict[str, OrderDepth] = {}
            market_trades: Dict[str, List[Trade]] = {}
            for product in PRODUCTS:
                row = rows_by_timestamp[timestamp].get(product)
                if row is None:
                    continue
                order_depths[product] = build_order_depth(row)
                market_trades[product] = trades[(timestamp, product)]
            entries.append(
                {
                    "timestamp": timestamp,
                    "order_depths": order_depths,
                    "market_trades": market_trades,
                }
            )

        market_days.append({"name": price_path.name, "entries": entries})
    return market_days


def build_timeline_cache(
    prices_root: Path,
    mask_prob: float,
    max_seeds: int,
    profiles: List[str],
    selected_days: List[str] | None = None,
) -> Dict[str, List[List[Dict]]]:
    cache: Dict[str, List[List[Dict]]] = {}
    for profile in profiles:
        cache[profile] = [
            build_timeline(prices_root, mask_prob, seed, profile, selected_days=selected_days)
            for seed in range(max_seeds)
        ]
    return cache


def run_scorecard_direct(
    baseline_cls,
    challenger_cls,
    market_cache: List[Dict],
    baseline_path: Path,
    challenger_path: Path,
    expect_pepper_unchanged: bool,
) -> Dict:
    overall: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    bucketed: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    pepper_drift_count = 0
    pepper_count = 0

    for day in market_cache:
        baseline = baseline_cls()
        challenger = challenger_cls()
        baseline_data = ""
        challenger_data = ""

        for entry in day["entries"]:
            common_state = {
                "timestamp": entry["timestamp"],
                "listings": {},
                "order_depths": entry["order_depths"],
                "own_trades": {product: [] for product in PRODUCTS},
                "market_trades": entry["market_trades"],
                "position": {},
                "observations": Observation({}, {}),
            }
            baseline_state = TradingState(traderData=baseline_data, **common_state)
            challenger_state = TradingState(traderData=challenger_data, **common_state)
            baseline_orders, _, baseline_data = baseline.run(baseline_state)
            challenger_orders, _, challenger_data = challenger.run(challenger_state)

            for product, order_depth in entry["order_depths"].items():
                old_orders = baseline_orders.get(product, [])
                new_orders = challenger_orders.get(product, [])
                accumulate(overall[product], old_orders, new_orders, order_depth)
                bucket_key = f"{product}|one={0 if order_depth.buy_orders and order_depth.sell_orders else (1 if order_depth.buy_orders else -1)}|spread={('tight' if not order_depth.buy_orders or not order_depth.sell_orders else ('tight' if min(order_depth.sell_orders)-max(order_depth.buy_orders) <= 8 else 'normal' if min(order_depth.sell_orders)-max(order_depth.buy_orders) <= 14 else 'wide'))}"
                accumulate(bucketed[bucket_key], old_orders, new_orders, order_depth)
                if product == INTARIAN_PEPPER_ROOT:
                    pepper_count += 1
                    if sorted((order.price, order.quantity) for order in old_orders) != sorted(
                        (order.price, order.quantity) for order in new_orders
                    ):
                        pepper_drift_count += 1

    return {
        "metadata": {
            "baseline": str(baseline_path),
            "challenger": str(challenger_path),
            "days": [day["name"] for day in market_cache],
            "expect_pepper_unchanged": expect_pepper_unchanged,
        },
        "product_summary": {product: finalize(stats) for product, stats in overall.items()},
        "bucket_summary": {bucket: finalize(stats) for bucket, stats in sorted(bucketed.items())},
        "gates": {
            "pepper_diff_rate": pepper_drift_count / pepper_count if pepper_count else 0.0,
            "pepper_gate_pass": (pepper_drift_count == 0) if expect_pepper_unchanged else None,
        },
    }


def compare_proxy_direct(baseline_cls, challenger_cls, timelines: List[List[Dict]], queue_share: float) -> Dict:
    baseline_runs: List[Dict] = []
    challenger_runs: List[Dict] = []
    deltas: Dict[str, List[float]] = defaultdict(list)

    for seed, timeline in enumerate(timelines):
        baseline_result = run_proxy_replay(baseline_cls, timeline, queue_share)
        challenger_result = run_proxy_replay(challenger_cls, timeline, queue_share)
        baseline_runs.append({"seed": seed, **baseline_result})
        challenger_runs.append({"seed": seed, **challenger_result})
        deltas["total_pnl"].append(challenger_result["final_total_pnl"] - baseline_result["final_total_pnl"])
        deltas["max_drawdown"].append(challenger_result["max_drawdown"] - baseline_result["max_drawdown"])
        for product in PRODUCTS:
            deltas[f"{product}_pnl"].append(
                challenger_result["final_product_pnl"][product] - baseline_result["final_product_pnl"][product]
            )
            deltas[f"{product}_position"].append(
                challenger_result["end_positions"][product] - baseline_result["end_positions"][product]
            )
            deltas[f"{product}_passive_fill_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_passive_fill_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_passive_fill_qty", 0.0)
            )
            deltas[f"{product}_taker_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_taker_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_taker_qty", 0.0)
            )
            deltas[f"{product}_forced_exit_qty"].append(
                challenger_result["fill_stats"].get(f"{product}_forced_exit_qty", 0.0)
                - baseline_result["fill_stats"].get(f"{product}_forced_exit_qty", 0.0)
            )
            deltas[f"{product}_taker_markout_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_taker_markout_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_taker_markout_pnl", 0.0)
            )
            deltas[f"{product}_passive_markout_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_passive_markout_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_passive_markout_pnl", 0.0)
            )
            deltas[f"{product}_inventory_carry_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_inventory_carry_pnl", 0.0)
            )
            deltas[f"{product}_forced_exit_pnl"].append(
                challenger_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
                - baseline_result["edge_stats"].get(f"{product}_forced_exit_pnl", 0.0)
            )

    delta_summary = {key: summarize_values(values) for key, values in sorted(deltas.items())}
    gates = {
        "median_total_pnl_delta": delta_summary["total_pnl"]["median"],
        "q1_total_pnl_delta": delta_summary["total_pnl"]["q1_like"],
        "median_max_drawdown_delta": delta_summary["max_drawdown"]["median"],
        "median_pepper_pnl_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_pnl"]["median"],
        "median_osmium_pnl_delta": delta_summary[f"{ASH_COATED_OSMIUM}_pnl"]["median"],
        "mean_pepper_passive_fill_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_passive_fill_qty"]["mean"],
        "mean_pepper_taker_qty_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_taker_qty"]["mean"],
        "mean_pepper_forced_exit_qty_delta": delta_summary[f"{INTARIAN_PEPPER_ROOT}_forced_exit_qty"]["mean"],
        "mean_osmium_passive_fill_delta": delta_summary[f"{ASH_COATED_OSMIUM}_passive_fill_qty"]["mean"],
        "mean_osmium_taker_qty_delta": delta_summary[f"{ASH_COATED_OSMIUM}_taker_qty"]["mean"],
        "mean_osmium_forced_exit_qty_delta": delta_summary[f"{ASH_COATED_OSMIUM}_forced_exit_qty"]["mean"],
    }
    gates["material_fill_change_pass"] = any(
        abs(gates[key]) > 0.0
        for key in [
            "mean_pepper_passive_fill_delta",
            "mean_pepper_taker_qty_delta",
            "mean_pepper_forced_exit_qty_delta",
            "mean_osmium_passive_fill_delta",
            "mean_osmium_taker_qty_delta",
            "mean_osmium_forced_exit_qty_delta",
        ]
    )
    gates["incremental_value_gate_pass"] = (
        gates["median_total_pnl_delta"] > 0
        and gates["q1_total_pnl_delta"] >= 0
        and gates["median_max_drawdown_delta"] <= 0
        and gates["material_fill_change_pass"]
    )
    gates["osmium_without_pepper_damage_pass"] = (
        gates["median_osmium_pnl_delta"] > 0 and gates["median_pepper_pnl_delta"] >= 0
    )
    for product in PRODUCTS:
        short = "pepper" if product == INTARIAN_PEPPER_ROOT else "osmium"
        gates[f"calibrated_median_{short}_pnl_delta"] = calibrated_proxy_delta(
            product, delta_summary[f"{product}_pnl"]["median"]
        )
        gates[f"calibrated_q1_{short}_pnl_delta"] = calibrated_proxy_delta(
            product, delta_summary[f"{product}_pnl"]["q1_like"]
        )
        markout_delta = (
            delta_summary[f"{product}_taker_markout_pnl"]["median"]
            + delta_summary[f"{product}_passive_markout_pnl"]["median"]
        )
        carry_delta = delta_summary[f"{product}_inventory_carry_pnl"]["median"]
        forced_exit_delta = delta_summary[f"{product}_forced_exit_pnl"]["median"]
        total_edge_delta = markout_delta + carry_delta + forced_exit_delta
        gates[f"median_{short}_markout_delta"] = markout_delta
        gates[f"median_{short}_carry_delta"] = carry_delta
        gates[f"median_{short}_forced_exit_delta"] = forced_exit_delta
        gates[f"{short}_carry_share"] = abs(carry_delta) / max(abs(total_edge_delta), 1.0)
        gates[f"{short}_forced_exit_share"] = abs(forced_exit_delta) / max(abs(total_edge_delta), 1.0)
    return {
        "delta_summary": delta_summary,
        "gates": gates,
        "baseline_runs": baseline_runs,
        "challenger_runs": challenger_runs,
    }


def compare_bucket_direct(
    baseline_cls,
    challenger_cls,
    timelines: List[List[Dict]],
    queue_share: float,
    top_buckets: int = 8,
) -> Dict:
    aggregated_baseline: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    aggregated_challenger: DefaultDict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for timeline in timelines:
        baseline_raw = run_bucket_replay(baseline_cls, timeline, queue_share)
        challenger_raw = run_bucket_replay(challenger_cls, timeline, queue_share)
        for bucket, stats in baseline_raw.items():
            for key, value in stats.items():
                if key == "max_abs_position":
                    aggregated_baseline[bucket][key] = max(aggregated_baseline[bucket].get(key, 0.0), value)
                else:
                    aggregated_baseline[bucket][key] += value
        for bucket, stats in challenger_raw.items():
            for key, value in stats.items():
                if key == "max_abs_position":
                    aggregated_challenger[bucket][key] = max(aggregated_challenger[bucket].get(key, 0.0), value)
                else:
                    aggregated_challenger[bucket][key] += value

    baseline_buckets = {bucket: finalize_bucket(stats) for bucket, stats in sorted(aggregated_baseline.items())}
    challenger_buckets = {bucket: finalize_bucket(stats) for bucket, stats in sorted(aggregated_challenger.items())}
    all_buckets = sorted(set(baseline_buckets) | set(challenger_buckets))
    delta_buckets = {
        bucket: bucket_diff(challenger_buckets.get(bucket, {}), baseline_buckets.get(bucket, {}))
        for bucket in all_buckets
    }
    ranked = sorted_bucket_deltas(delta_buckets, top_buckets)
    gates = {
        "best_pepper_bucket_edge_delta": ranked["pepper_positive"][0]["total_edge_pnl"] if ranked["pepper_positive"] else 0.0,
        "best_osmium_bucket_edge_delta": ranked["osmium_positive"][0]["total_edge_pnl"] if ranked["osmium_positive"] else 0.0,
        "worst_osmium_bucket_edge_delta": ranked["osmium_negative"][0]["total_edge_pnl"] if ranked["osmium_negative"] else 0.0,
        "worst_pepper_bucket_edge_delta": ranked["pepper_negative"][0]["total_edge_pnl"] if ranked["pepper_negative"] else 0.0,
        "positive_bucket_count": sum(1 for stats in delta_buckets.values() if stats["total_edge_pnl"] > 0),
        "negative_bucket_count": sum(1 for stats in delta_buckets.values() if stats["total_edge_pnl"] < 0),
    }
    gates["cross_product_containment_pass"] = gates["worst_pepper_bucket_edge_delta"] >= 0.0
    gates["osmium_incremental_edge_pass"] = gates["best_osmium_bucket_edge_delta"] > 0.0
    gates["pepper_incremental_edge_pass"] = gates["best_pepper_bucket_edge_delta"] > 0.0
    return {
        "delta_bucket_summary": delta_buckets,
        "ranked_deltas": ranked,
        "gates": gates,
    }


def run_bundle_direct(
    baseline_cls,
    challenger_cls,
    baseline_path: Path,
    challenger_path: Path,
    market_cache: List[Dict],
    timelines: List[List[Dict]],
    queue_share: float,
    focus_product: str,
    expect_pepper_unchanged: bool,
) -> Dict:
    scorecard = run_scorecard_direct(
        baseline_cls,
        challenger_cls,
        market_cache,
        baseline_path,
        challenger_path,
        expect_pepper_unchanged,
    )
    proxy = compare_proxy_direct(baseline_cls, challenger_cls, timelines, queue_share)
    attribution = compare_bucket_direct(baseline_cls, challenger_cls, timelines, queue_share)
    recommendation = classify(scorecard, proxy, attribution, baseline_path, challenger_path, focus_product)
    target_product = focus_product
    return {
        "metadata": {
            "baseline": str(baseline_path),
            "challenger": str(challenger_path),
            "focus_product": focus_product,
            "expect_pepper_unchanged": expect_pepper_unchanged,
        },
        "bundle_gates": {
            "self_check_exact_pass": recommendation.get("self_check_exact_pass", False),
            "candidate_has_material_local_effect": scorecard.get("product_summary", {}).get(target_product, {}).get("diff_rate", 0.0) > 0.0
            or proxy.get("gates", {}).get("material_fill_change_pass", False),
        },
        "scorecard_gates": scorecard.get("gates", {}),
        "proxy_gates": proxy.get("gates", {}),
        "attribution_gates": attribution.get("gates", {}),
        "locality_gate": recommendation.get("locality", {}),
        "recommendation": recommendation,
    }


def profile_metrics(bundle: Dict) -> Dict[str, float]:
    recommendation = bundle["recommendation"]
    proxy = bundle["proxy_gates"]
    focus_product = recommendation.get("focus_product", ASH_COATED_OSMIUM)
    target_key = "pepper" if focus_product == INTARIAN_PEPPER_ROOT else "osmium"
    return {
        "verdict_rank": VERDICT_RANK.get(recommendation["verdict"], -1),
        "median_total_pnl_delta": proxy.get("median_total_pnl_delta", 0.0),
        "q1_total_pnl_delta": proxy.get("q1_total_pnl_delta", 0.0),
        "median_max_drawdown_delta": proxy.get("median_max_drawdown_delta", 0.0),
        "target_pnl_delta": proxy.get(f"median_{target_key}_pnl_delta", 0.0),
        "target_calibrated_pnl_delta": proxy.get(f"calibrated_median_{target_key}_pnl_delta", 0.0),
        "target_q1_calibrated_pnl_delta": proxy.get(f"calibrated_q1_{target_key}_pnl_delta", 0.0),
        "target_carry_share": proxy.get(f"{target_key}_carry_share", 0.0),
        "material_fill_change_pass": bool(proxy.get("material_fill_change_pass", False)),
        "incremental_value_gate_pass": bool(proxy.get("incremental_value_gate_pass", False)),
        "pepper_diff_rate": recommendation.get("pepper_diff_rate", 0.0),
        "osmium_diff_rate": recommendation.get("osmium_diff_rate", 0.0),
        "locality_pass": bool(recommendation.get("locality", {}).get("locality_pass", True)),
    }


def fallback_profile_bundle(profile_name: str, reason: str) -> Dict[str, object]:
    return {
        "metadata": {"profile": profile_name},
        "proxy_gates": {},
        "recommendation": {
            "verdict": "reject_local",
            "focus_product": ASH_COATED_OSMIUM,
            "pepper_diff_rate": 1.0,
            "osmium_diff_rate": 1.0,
            "reasons": [reason],
            "locality": {"locality_pass": False},
        },
    }


def summary_row(candidate: Dict, diverse: Dict, restore: Dict, runtime_seconds: float, aborted: bool) -> Dict[str, object]:
    profile_outputs = diverse.get("profile_outputs", {})
    iid = profile_outputs.get("iid") or fallback_profile_bundle("iid", "Missing iid profile output.")
    sticky = profile_outputs.get("sticky") or fallback_profile_bundle("sticky", "Missing sticky profile output.")
    restore_metrics = profile_metrics(restore)
    iid_metrics = profile_metrics(iid)
    sticky_metrics = profile_metrics(sticky)
    restore_verdict = restore["recommendation"]["verdict"]
    min_q1 = min(iid_metrics["q1_total_pnl_delta"], sticky_metrics["q1_total_pnl_delta"])
    min_median = min(iid_metrics["median_total_pnl_delta"], sticky_metrics["median_total_pnl_delta"])
    worst_dd = max(iid_metrics["median_max_drawdown_delta"], sticky_metrics["median_max_drawdown_delta"])
    suite_verdict = diverse["suite_summary"]["verdict"]
    pepper_clean = iid_metrics["pepper_diff_rate"] == 0.0 and sticky_metrics["pepper_diff_rate"] == 0.0
    restore_pass = restore_verdict in {"eligible_for_official_batch", "needs_human_review", "self_check_pass"}
    restore_reject = restore_verdict == "reject_local"
    worst_target_carry_share = max(iid_metrics["target_carry_share"], sticky_metrics["target_carry_share"])
    locality_pass = iid_metrics["locality_pass"] and sticky_metrics["locality_pass"] and restore_metrics["locality_pass"]
    score = [
        0 if restore_reject else 1,
        VERDICT_RANK.get(suite_verdict, -1),
        VERDICT_RANK.get(restore_verdict, -1),
        1 if locality_pass else 0,
        1 if min_q1 >= 0.0 else 0,
        restore_metrics["target_q1_calibrated_pnl_delta"],
        min(iid_metrics["target_q1_calibrated_pnl_delta"], sticky_metrics["target_q1_calibrated_pnl_delta"]),
        restore_metrics["target_calibrated_pnl_delta"],
        min(iid_metrics["target_calibrated_pnl_delta"], sticky_metrics["target_calibrated_pnl_delta"]),
        -worst_target_carry_share,
        -worst_dd,
    ]
    return {
        "label": candidate["label"],
        "path": str(candidate["path"]),
        "kind": candidate["kind"],
        "thesis": candidate["thesis"],
        "aborted_for_budget": aborted,
        "runtime_seconds": runtime_seconds,
        "suite_verdict": suite_verdict,
        "suite_reasons": diverse["suite_summary"]["reasons"],
        "restore_verdict": restore_verdict,
        "restore_pass": restore_pass,
        "pepper_clean": pepper_clean,
        "locality_pass": locality_pass,
        "min_q1_total_pnl_delta": min_q1,
        "min_median_total_pnl_delta": min_median,
        "worst_median_max_drawdown_delta": worst_dd,
        "worst_target_carry_share": worst_target_carry_share,
        "restore_q1_total_pnl_delta": restore_metrics["q1_total_pnl_delta"],
        "restore_median_total_pnl_delta": restore_metrics["median_total_pnl_delta"],
        "iid": iid_metrics,
        "sticky": sticky_metrics,
        "restore_masked": restore_metrics,
        "score_tuple": score,
    }


def main() -> None:
    args = parse_args()
    total_start = time.perf_counter()
    selected_candidates = [
        candidate for candidate in CANDIDATES if args.candidate_labels is None or candidate["label"] in args.candidate_labels
    ]
    max_seeds = max(args.seeds, args.restore_seeds)
    profiles = ["iid", "sticky"] if args.skip_restore else ["iid", "sticky", "restore_masked"]

    market_cache = load_market_cache(args.prices_root, args.days)
    timeline_cache = build_timeline_cache(args.prices_root, args.mask_prob, max_seeds, profiles, args.days)
    baseline_cls = load_trader_class(args.baseline, "idea_library_baseline")
    expect_pepper_unchanged = args.focus_product != INTARIAN_PEPPER_ROOT

    rows: List[Dict[str, object]] = []
    aborted_candidates: List[str] = []

    for index, candidate in enumerate(selected_candidates):
        elapsed_total = time.perf_counter() - total_start
        remaining_candidates = len(selected_candidates) - index
        remaining_budget = args.total_budget_seconds - elapsed_total
        if remaining_budget <= 0.0:
            aborted_candidates.extend(item["label"] for item in selected_candidates[index:])
            break

        per_budget = min(args.per_candidate_budget_seconds, remaining_budget / max(remaining_candidates, 1))
        candidate_start = time.perf_counter()
        challenger_cls = load_trader_class(candidate["path"], f"idea_library_{candidate['label']}")
        diverse_profiles: Dict[str, Dict] = {}
        aborted = False
        skipped_restore_for_budget = False

        for profile in ["iid", "sticky"]:
            bundle = run_bundle_direct(
                baseline_cls,
                challenger_cls,
                args.baseline,
                candidate["path"],
                market_cache,
                timeline_cache[profile][: args.seeds],
                args.queue_share,
                args.focus_product,
                expect_pepper_unchanged,
            )
            diverse_profiles[profile] = bundle
            if time.perf_counter() - candidate_start > per_budget:
                aborted = True
                break

        remaining_candidate_budget = per_budget - (time.perf_counter() - candidate_start)
        if not aborted and not args.skip_restore and remaining_candidate_budget < max(8.0, 0.20 * per_budget):
            skipped_restore_for_budget = True

        if aborted or args.skip_restore or skipped_restore_for_budget:
            restore_bundle = {
                "bundle_gates": {},
                "scorecard_gates": {},
                "proxy_gates": {},
                "attribution_gates": {},
                "recommendation": {
                    "verdict": "reject_local" if aborted or skipped_restore_for_budget else "indistinguishable_local",
                    "reasons": (
                        ["candidate_time_budget_exceeded"]
                        if aborted
                        else ["restore_skipped_for_budget"]
                        if skipped_restore_for_budget
                        else ["restore_skipped"]
                    ),
                    "osmium_diff_rate": 0.0,
                    "pepper_diff_rate": 0.0,
                    "focus_product": args.focus_product,
                    "target_diff_rate": 0.0,
                    "other_diff_rate": 0.0,
                    "locality": {"locality_pass": False if aborted or skipped_restore_for_budget else True},
                    "strongest_target_bucket": {},
                    "worst_other_bucket": {},
                    "self_check_exact_pass": False,
                },
            }
        else:
            restore_bundle = run_bundle_direct(
                baseline_cls,
                challenger_cls,
                args.baseline,
                candidate["path"],
                market_cache,
                timeline_cache["restore_masked"][: args.restore_seeds],
                args.queue_share,
                args.focus_product,
                expect_pepper_unchanged,
            )

        suite_summary = aggregate_verdict(diverse_profiles)
        diverse = {"profile_outputs": diverse_profiles, "suite_summary": suite_summary}
        runtime_seconds = time.perf_counter() - candidate_start
        if aborted or skipped_restore_for_budget:
            aborted_candidates.append(candidate["label"])
        rows.append(summary_row(candidate, diverse, restore_bundle, runtime_seconds, aborted))

    rows.sort(key=lambda item: tuple(item["score_tuple"]), reverse=True)
    output = {
        "metadata": {
            "baseline": str(args.baseline),
            "prices_root": str(args.prices_root),
            "selected_days": list(args.days or []),
            "evaluated_days": [day["name"] for day in market_cache],
            "selected_candidates": [candidate["label"] for candidate in selected_candidates],
            "mask_probability": args.mask_prob,
            "seeds": args.seeds,
            "restore_seeds": args.restore_seeds,
            "total_budget_seconds": args.total_budget_seconds,
            "per_candidate_budget_seconds": args.per_candidate_budget_seconds,
            "focus_product": args.focus_product,
        },
        "aborted_candidates": aborted_candidates,
        "ranked_candidates": rows,
        "best_candidate": rows[0] if rows else None,
        "total_runtime_seconds": time.perf_counter() - total_start,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote idea library summary to {args.output}")


if __name__ == "__main__":
    main()
