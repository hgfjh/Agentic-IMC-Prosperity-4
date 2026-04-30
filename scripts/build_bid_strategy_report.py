import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from proxy_replay_compare import run_proxy_replay
from replay_utils import build_timeline, load_trader_class


OFFICIAL_ANCHOR_PATH = ROOT / "tasks" / "generated" / "official_batch_anchor.json"
LOCAL_CALIBRATION_PATH = ROOT / "tasks" / "generated" / "local_official_calibration_report.json"
ROUND_AWARE_PATTERN_PATH = ROOT / "tasks" / "generated" / "round_aware_official_pattern_report.json"

REJECTED_PROFILES = ("sticky", "side_shock")
ACCEPTED_PROFILES = ("restore_masked", "full_raw", "insert_lite")
QUEUE_SHARES = (0.45, 0.50, 0.55)
DEFAULT_SEEDS = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build expanded Round 2 bid strategy report.")
    parser.add_argument(
        "--trader",
        type=Path,
        default=ROOT / "algorithm.py",
    )
    parser.add_argument(
        "--prices-root",
        type=Path,
        default=ROOT / "ROUND_2",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "tasks" / "generated" / "bid_strategy_report.json",
    )
    parser.add_argument("--mask-prob", type=float, default=0.20)
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def summarize(values: List[float]) -> Dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {
            "count": 0,
            "mean": 0.0,
            "median": 0.0,
            "q1_like": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    q1_index = max(0, min(len(ordered) - 1, len(ordered) // 4))
    return {
        "count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "median": ordered[len(ordered) // 2],
        "q1_like": ordered[q1_index],
        "min": ordered[0],
        "max": ordered[-1],
    }


def full_raw_timeline(prices_root: Path) -> List[Dict]:
    return build_timeline(prices_root, 0.0, 0, "iid")


def load_calibration_constants() -> Dict[str, float]:
    local = load_json(LOCAL_CALIBRATION_PATH)
    pattern = load_json(ROUND_AWARE_PATTERN_PATH)
    empirical = local["aggregate_patterns"]["empirical_scales"]
    official = pattern["calibration_patterns"]
    return {
        "mixed_scale": float(official["mixed_scale"]),
        "loser_scale_q1": float(official["loser_scale_q1"]),
        "mixed_pepper_delta": float(official["mixed_pepper_delta"]),
        "loser_pepper_delta_q1": float(official["loser_pepper_delta_q1"]),
        "hidden_leak_pepper_delta_median": float(official["hidden_leak_pepper_delta_median"]),
        "mean_profit_scale_median": float(empirical["mean_profit_scale_median"]),
        "mean_profit_scale_q1": float(empirical["mean_profit_scale_q1"]),
    }


def compute_profile_results(
    trader_cls,
    prices_root: Path,
    mask_prob: float,
    seeds: int,
) -> Dict[Tuple[str, float, int], float]:
    cache: Dict[Tuple[str, float, int], float] = {}
    raw_timeline = full_raw_timeline(prices_root)
    for queue_share in QUEUE_SHARES:
        cache[("full_raw", queue_share, 0)] = run_proxy_replay(trader_cls, raw_timeline, queue_share)["final_total_pnl"]
        for profile in set(REJECTED_PROFILES) | {"restore_masked", "insert_lite"}:
            for seed in range(seeds):
                timeline = build_timeline(prices_root, mask_prob, seed, profile)
                cache[(profile, queue_share, seed)] = run_proxy_replay(
                    trader_cls,
                    timeline,
                    queue_share,
                )["final_total_pnl"]
    return cache


def build_local_uplift_scenarios(
    cache: Dict[Tuple[str, float, int], float],
    seeds: int,
) -> Dict[str, Dict]:
    scenarios: Dict[str, Dict] = {}
    pooled_uplifts: List[float] = []
    for rejected_profile in REJECTED_PROFILES:
        for accepted_profile in ACCEPTED_PROFILES:
            uplifts: List[float] = []
            for queue_share in QUEUE_SHARES:
                for seed in range(seeds):
                    rejected = cache[(rejected_profile, queue_share, seed)]
                    accepted_seed = 0 if accepted_profile == "full_raw" else seed
                    accepted = cache[(accepted_profile, queue_share, accepted_seed)]
                    uplifts.append(accepted - rejected)
            name = f"{rejected_profile}_to_{accepted_profile}"
            scenarios[name] = {
                "rejected_profile": rejected_profile,
                "accepted_profile": accepted_profile,
                "uplifts": uplifts,
                "summary": summarize(uplifts),
            }
            if rejected_profile == "sticky":
                pooled_uplifts.extend(uplifts)
    scenarios["sticky_primary_pool"] = {
        "rejected_profile": "sticky",
        "accepted_profile": "pooled",
        "uplifts": pooled_uplifts,
        "summary": summarize(pooled_uplifts),
    }
    return scenarios


def transfer_worlds(local_summary: Dict[str, float], calibration: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    median_local = float(local_summary["median"])
    q1_local = float(local_summary["q1_like"])
    min_local = float(local_summary["min"])
    mixed_scale = calibration["mixed_scale"]
    loser_scale = calibration["loser_scale_q1"]
    hidden_leak = calibration["hidden_leak_pepper_delta_median"]
    mixed_leak = calibration["mixed_pepper_delta"]
    loser_leak = calibration["loser_pepper_delta_q1"]
    return {
        "optimistic_scale_only": {
            "accepted_incremental": mixed_scale * max(0.0, median_local),
            "source_local_stat": median_local,
        },
        "base_hidden_leak": {
            "accepted_incremental": mixed_scale * median_local + hidden_leak,
            "source_local_stat": median_local,
        },
        "conservative_mixed_q1": {
            "accepted_incremental": mixed_scale * q1_local + mixed_leak,
            "source_local_stat": q1_local,
        },
        "pessimistic_loser_q1": {
            "accepted_incremental": loser_scale * q1_local + loser_leak,
            "source_local_stat": q1_local,
        },
        "disaster_min_tail": {
            "accepted_incremental": loser_scale * min_local + loser_leak,
            "source_local_stat": min_local,
        },
        "zero_transfer": {
            "accepted_incremental": 0.0,
            "source_local_stat": 0.0,
        },
    }


def cutoff_worlds() -> List[Dict[str, float | str]]:
    return [
        {
            "name": "cheap_field",
            "cutoff": 150.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.10,
        },
        {
            "name": "frugal_field",
            "cutoff": 400.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.15,
        },
        {
            "name": "public_reasonable",
            "cutoff": 900.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.20,
        },
        {
            "name": "repo_anchor_cluster",
            "cutoff": 1200.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.25,
        },
        {
            "name": "crowded_overbid",
            "cutoff": 1600.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.20,
        },
        {
            "name": "arms_race",
            "cutoff": 2200.0,
            "weight_equal": 1.0,
            "weight_public_llm": 0.10,
        },
    ]


def bid_policies() -> List[Dict[str, float | str]]:
    return [
        {"name": "zero", "bid": 0.0},
        {"name": "token_odd", "bid": 73.0},
        {"name": "low_defensive", "bid": 137.0},
        {"name": "frugal_anchor", "bid": 413.0},
        {"name": "cheap_sniper", "bid": 887.0},
        {"name": "public_anchor", "bid": 1200.0},
        {"name": "odd_anchor_plus", "bid": 1287.0},
        {"name": "crowd_jump", "bid": 1601.0},
        {"name": "arms_race", "bid": 2501.0},
    ]


def evaluate_policies(
    policies: List[Dict[str, float | str]],
    worlds: Dict[str, Dict[str, float]],
    cutoffs: List[Dict[str, float | str]],
    baseline_stats: Dict[str, float],
) -> List[Dict]:
    results: List[Dict] = []
    equal_total = sum(float(cutoff["weight_equal"]) for cutoff in cutoffs)
    llm_total = sum(float(cutoff["weight_public_llm"]) for cutoff in cutoffs)
    for policy in policies:
        bid = float(policy["bid"])
        scenario_rows: List[Dict] = []
        incremental_values: List[float] = []
        equal_weight_mean = 0.0
        llm_weight_mean = 0.0
        for cutoff in cutoffs:
            accepted = bid > float(cutoff["cutoff"])
            for world_name, world in worlds.items():
                accepted_incremental = float(world["accepted_incremental"]) - bid if accepted else 0.0
                incremental_values.append(accepted_incremental)
                row = {
                    "cutoff_world": cutoff["name"],
                    "transfer_world": world_name,
                    "accepted": accepted,
                    "incremental_value": accepted_incremental,
                    "q1_final_profit": baseline_stats["q1_like_profit"] + accepted_incremental,
                    "min_final_profit": baseline_stats["min_profit"] + accepted_incremental,
                }
                scenario_rows.append(row)
                equal_weight_mean += accepted_incremental * float(cutoff["weight_equal"])
                llm_weight_mean += accepted_incremental * float(cutoff["weight_public_llm"])
        summary = summarize(incremental_values)
        results.append(
            {
                "name": policy["name"],
                "bid": bid,
                "incremental_summary": summary,
                "equal_weight_mean_incremental": equal_weight_mean / max(equal_total, 1.0) / max(len(worlds), 1),
                "llm_weight_mean_incremental": llm_weight_mean / max(llm_total, 1.0) / max(len(worlds), 1),
                "worst_case_final_profit": baseline_stats["min_profit"] + summary["min"],
                "q1_like_final_profit": baseline_stats["q1_like_profit"] + summary["q1_like"],
                "scenario_rows": scenario_rows,
            }
        )
    results.sort(key=lambda item: (item["incremental_summary"]["min"], item["incremental_summary"]["q1_like"], item["llm_weight_mean_incremental"]), reverse=True)
    return results


def main() -> None:
    args = parse_args()
    calibration = load_calibration_constants()
    official_anchor = load_json(OFFICIAL_ANCHOR_PATH)["summary"]
    trader_cls = load_trader_class(args.trader, "bid_strategy_report_mod")
    cache = compute_profile_results(trader_cls, args.prices_root, args.mask_prob, args.seeds)
    local_scenarios = build_local_uplift_scenarios(cache, args.seeds)
    primary_local = local_scenarios["sticky_primary_pool"]["summary"]
    worlds = transfer_worlds(primary_local, calibration)
    policies = evaluate_policies(bid_policies(), worlds, cutoff_worlds(), official_anchor)

    report = {
        "metadata": {
            "trader": str(args.trader),
            "prices_root": str(args.prices_root),
            "mask_prob": args.mask_prob,
            "seeds": args.seeds,
            "queue_shares": list(QUEUE_SHARES),
            "rejected_profiles": list(REJECTED_PROFILES),
            "accepted_profiles": list(ACCEPTED_PROFILES),
        },
        "no_access_baseline": {
            "mean_profit": official_anchor["mean_profit"],
            "q1_like_profit": official_anchor["q1_like_profit"],
            "min_profit": official_anchor["min_profit"],
            "mean_max_drawdown": official_anchor["mean_max_drawdown"],
        },
        "calibration_constants": calibration,
        "local_access_uplift_scenarios": {
            name: {
                "rejected_profile": payload["rejected_profile"],
                "accepted_profile": payload["accepted_profile"],
                "summary": payload["summary"],
            }
            for name, payload in local_scenarios.items()
        },
        "transfer_worlds": worlds,
        "cutoff_worlds": cutoff_worlds(),
        "policy_rankings": policies,
        "recommended_by_minimax": policies[0] if policies else None,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"Wrote bid strategy report to {args.output}")


if __name__ == "__main__":
    main()
