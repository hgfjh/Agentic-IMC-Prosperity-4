import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "tasks" / "generated"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build conservative local-to-official calibration report.")
    parser.add_argument(
        "--output",
        type=Path,
        default=GENERATED / "local_official_calibration_report.json",
    )
    return parser.parse_args()


def mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def median(values: List[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.0


def q1_like(values: List[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, min(len(ordered) - 1, len(ordered) // 4))]


def safe_read_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


KNOWN_CASES = [
    {
        "case_id": "anchor_reference",
        "label": "anchor_reference",
        "official_batch": GENERATED / "official_batch_anchor.json",
        "local_artifacts": [
            GENERATED / "anchor_reference_diverse.json",
            GENERATED / "anchor_reference_restore.json",
        ],
    },
    {
        "case_id": "old_anchor_family",
        "label": "old_anchor_family",
        "official_batch": GENERATED / "official_batch_old_anchor_family.json",
        "local_artifacts": [
            GENERATED / "diversified_offline_old_anchor_family_fixed.json",
            GENERATED / "offline_approval_old_anchor_family.json",
        ],
    },
    {
        "case_id": "rejected_reserve",
        "label": "rejected_reserve",
        "official_batch": GENERATED / "official_batch_rejected_reserve.json",
        "local_artifacts": [
            GENERATED / "diversified_offline_rejected_reserve_fixed.json",
            GENERATED / "offline_approval_rejected_reserve.json",
        ],
    },
    {
        "case_id": "ultra_batch_a",
        "label": "osmium_stable_passive_lean_ultra_batch_a",
        "official_batch": GENERATED / "official_batch_310829_311008.json",
        "local_artifacts": [
            GENERATED / "diversified_offline_osmium_stable_passive_lean_ultra_round1.json",
            GENERATED / "offline_approval_osmium_stable_passive_lean_ultra_restore.json",
        ],
    },
    {
        "case_id": "ultra_batch_b",
        "label": "osmium_stable_passive_lean_ultra_batch_b",
        "official_batch": GENERATED / "official_batch_311280_311431.json",
        "local_artifacts": [
            GENERATED / "diversified_offline_osmium_stable_passive_lean_ultra_round1.json",
            GENERATED / "offline_approval_osmium_stable_passive_lean_ultra_restore.json",
        ],
    },
    {
        "case_id": "clip_batch",
        "label": "osmium_stable_passive_lean_clip",
        "official_batch": GENERATED / "official_batch_320043_320635.json",
        "local_artifacts": [
            GENERATED / "osmium_stable_passive_lean_clip_round2_v1.json",
            GENERATED / "osmium_stable_passive_lean_clip_round1_sticky_v3.json",
        ],
    },
]


PENDING_CASES = [
    {
        "case_id": "current_trusted",
        "label": "osmium_wide_passive_micro_trusted",
        "local_artifacts": [
            GENERATED / "osmium_wide_passive_micro_trusted_round1_v1.json",
            GENERATED / "osmium_wide_passive_micro_trusted_round2_v1.json",
            GENERATED / "osmium_wide_passive_micro_trusted_round1_sticky_v3.json",
            GENERATED / "osmium_wide_passive_micro_trusted_round2_sticky_v3.json",
        ],
    },
    {
        "case_id": "exec_light_84",
        "label": "osmium_wide_passive_micro_exec_light_84",
        "local_artifacts": [
            GENERATED / "osmium_wide_passive_micro_exec_light_84_round1_diverse_v1.json",
            GENERATED / "osmium_wide_passive_micro_exec_light_84_round2_diverse_v1.json",
        ],
    },
    {
        "case_id": "wide_bias_only_plus_partial",
        "label": "osmium_wide_bias_only_plus_partial",
        "local_artifacts": [
            GENERATED / "osmium_wide_bias_only_plus_round1_sticky_v1.json",
            GENERATED / "osmium_wide_bias_only_plus_round2_sticky_v1.json",
        ],
    },
]


def extract_profile_rows(payload: Dict) -> List[Dict]:
    rows: List[Dict] = []
    if "suite_summary" in payload and "profile_outputs" in payload:
        for profile_name, profile_payload in payload["profile_outputs"].items():
            rows.extend(extract_profile_rows(profile_payload))
        return rows

    recommendation = payload.get("recommendation")
    proxy_gates = payload.get("proxy_gates")
    metadata = payload.get("metadata")
    if not recommendation or not proxy_gates or not metadata:
        return rows

    prices_root = str(metadata.get("prices_root", ""))
    round_name = Path(prices_root).name if prices_root else "UNKNOWN"
    profile_name = metadata.get("path_profile", "unknown")
    focus_product = recommendation.get("focus_product", metadata.get("focus_product"))
    row = {
        "round": round_name,
        "profile": profile_name,
        "verdict": recommendation.get("verdict"),
        "reasons": recommendation.get("reasons", []),
        "focus_product": focus_product,
        "median_total_pnl_delta": proxy_gates.get("median_total_pnl_delta", 0.0),
        "q1_total_pnl_delta": proxy_gates.get("q1_total_pnl_delta", 0.0),
        "median_max_drawdown_delta": proxy_gates.get("median_max_drawdown_delta", 0.0),
        "median_osmium_pnl_delta": proxy_gates.get("median_osmium_pnl_delta", 0.0),
        "median_pepper_pnl_delta": proxy_gates.get("median_pepper_pnl_delta", 0.0),
        "calibrated_median_osmium_pnl_delta": proxy_gates.get(
            "calibrated_median_osmium_pnl_delta",
            proxy_gates.get("median_osmium_pnl_delta", 0.0),
        ),
        "calibrated_median_pepper_pnl_delta": proxy_gates.get(
            "calibrated_median_pepper_pnl_delta",
            proxy_gates.get("median_pepper_pnl_delta", 0.0),
        ),
        "osmium_carry_share": proxy_gates.get("osmium_carry_share", 0.0),
        "pepper_carry_share": proxy_gates.get("pepper_carry_share", 0.0),
        "incremental_value_gate_pass": proxy_gates.get("incremental_value_gate_pass", False),
        "material_fill_change_pass": proxy_gates.get("material_fill_change_pass", False),
        "pepper_diff_rate": recommendation.get("pepper_diff_rate", 0.0),
        "osmium_diff_rate": recommendation.get("osmium_diff_rate", 0.0),
        "locality_pass": payload.get("locality_gate", {}).get("locality_pass", True),
    }
    rows.append(row)
    return rows


def dedupe_profile_rows(rows: List[Dict]) -> List[Dict]:
    # Later artifacts override earlier ones so latest realism passes win.
    by_key: Dict[Tuple[str, str], Dict] = {}
    for row in rows:
        by_key[(row["round"], row["profile"])] = row
    return list(by_key.values())


def round1_state(rows: List[Dict]) -> str:
    round1_rows = [row for row in rows if row["round"] == "ROUND_1"]
    if not round1_rows:
        return "unknown"
    verdicts = {row["verdict"] for row in round1_rows}
    if "reject_local" in verdicts:
        return "reject"
    if "needs_human_review" in verdicts:
        return "human"
    if verdicts.issubset({"eligible_for_official_batch", "self_check_pass", "indistinguishable_local"}):
        return "clean"
    return "mixed"


def carry_bucket(max_carry_share: float) -> str:
    if max_carry_share <= 0.10:
        return "low"
    if max_carry_share <= 0.50:
        return "medium"
    return "high"


def summarize_local_case(local_artifacts: List[Path]) -> Dict:
    raw_rows: List[Dict] = []
    existing_artifacts: List[str] = []
    for artifact_path in local_artifacts:
        payload = safe_read_json(artifact_path)
        if payload is None:
            continue
        existing_artifacts.append(str(artifact_path))
        raw_rows.extend(extract_profile_rows(payload))

    rows = dedupe_profile_rows(raw_rows)
    verdict_counts: Dict[str, int] = {}
    for row in rows:
        verdict_counts[row["verdict"]] = verdict_counts.get(row["verdict"], 0) + 1

    median_total_values = [row["median_total_pnl_delta"] for row in rows]
    q1_values = [row["q1_total_pnl_delta"] for row in rows]
    dd_values = [row["median_max_drawdown_delta"] for row in rows]
    calibrated_osmium_values = [row["calibrated_median_osmium_pnl_delta"] for row in rows]
    calibrated_pepper_values = [row["calibrated_median_pepper_pnl_delta"] for row in rows]
    max_carry = max((row["osmium_carry_share"] for row in rows), default=0.0)

    return {
        "artifact_count": len(existing_artifacts),
        "artifacts": existing_artifacts,
        "profile_count": len(rows),
        "profiles": rows,
        "verdict_counts": verdict_counts,
        "round1_state": round1_state(rows),
        "worst_local_total_delta": min(median_total_values) if median_total_values else 0.0,
        "worst_local_q1_delta": min(q1_values) if q1_values else 0.0,
        "worst_local_dd_delta": max(dd_values) if dd_values else 0.0,
        "mean_local_total_delta": mean(median_total_values),
        "mean_local_calibrated_osmium_delta": mean(calibrated_osmium_values),
        "mean_local_calibrated_pepper_delta": mean(calibrated_pepper_values),
        "max_osmium_carry_share": max_carry,
        "carry_bucket": carry_bucket(max_carry),
        "locality_fail_count": sum(not row["locality_pass"] for row in rows),
        "pepper_drift_max": max((row["pepper_diff_rate"] for row in rows), default=0.0),
        "all_profiles_incremental": all(row["incremental_value_gate_pass"] for row in rows) if rows else False,
        "all_profiles_material": all(row["material_fill_change_pass"] for row in rows) if rows else False,
    }


def load_official_summary(path: Path) -> Dict:
    payload = safe_read_json(path)
    if payload is None:
        return {}
    return payload["summary"]


def official_delta(summary: Dict, anchor_summary: Dict) -> Dict:
    if not summary:
        return {}
    return {
        "mean_profit_delta": summary["mean_profit"] - anchor_summary["mean_profit"],
        "median_profit_delta": summary["median_profit"] - anchor_summary["median_profit"],
        "q1_profit_delta": summary["q1_like_profit"] - anchor_summary["q1_like_profit"],
        "mean_pepper_delta": summary["mean_pepper_pnl"] - anchor_summary["mean_pepper_pnl"],
        "mean_osmium_delta": summary["mean_osmium_pnl"] - anchor_summary["mean_osmium_pnl"],
        "median_dd_delta": summary["median_max_drawdown"] - anchor_summary["median_max_drawdown"],
        "mean_dd_delta": summary["mean_max_drawdown"] - anchor_summary["mean_max_drawdown"],
    }


def nearest_analogs(target: Dict, known_cases: List[Dict], limit: int = 3) -> List[Dict]:
    target_local = target["local_summary"]

    def distance(case: Dict) -> float:
        local = case["local_summary"]
        dist = 0.0
        if local["round1_state"] != target_local["round1_state"]:
            dist += 2.0
        if local["carry_bucket"] != target_local["carry_bucket"]:
            dist += 1.0
        dist += min(3.0, abs(local["worst_local_dd_delta"] - target_local["worst_local_dd_delta"]) / 32.0)
        dist += min(3.0, abs(local["worst_local_q1_delta"] - target_local["worst_local_q1_delta"]) / 500.0)
        dist += min(3.0, abs(local["mean_local_total_delta"] - target_local["mean_local_total_delta"]) / 500.0)
        return dist

    ranked = sorted(
        (
            {
                "case_id": case["case_id"],
                "label": case["label"],
                "distance": distance(case),
                "official_delta_vs_anchor": case.get("official_delta_vs_anchor", {}),
                "local_round1_state": case["local_summary"]["round1_state"],
                "local_carry_bucket": case["local_summary"]["carry_bucket"],
            }
            for case in known_cases
            if case.get("official_delta_vs_anchor")
        ),
        key=lambda item: item["distance"],
    )
    return ranked[:limit]


def summarize_patterns(known_cases: List[Dict]) -> Dict:
    non_anchor = [case for case in known_cases if case["case_id"] != "anchor_reference"]
    by_round1: Dict[str, List[Dict]] = {}
    by_carry: Dict[str, List[Dict]] = {}
    for case in non_anchor:
        by_round1.setdefault(case["local_summary"]["round1_state"], []).append(case)
        by_carry.setdefault(case["local_summary"]["carry_bucket"], []).append(case)

    def summarize_group(cases: List[Dict]) -> Dict:
        if not cases:
            return {}
        mean_profit = [case["official_delta_vs_anchor"]["mean_profit_delta"] for case in cases]
        q1_profit = [case["official_delta_vs_anchor"]["q1_profit_delta"] for case in cases]
        pepper = [case["official_delta_vs_anchor"]["mean_pepper_delta"] for case in cases]
        osmium = [case["official_delta_vs_anchor"]["mean_osmium_delta"] for case in cases]
        return {
            "count": len(cases),
            "median_mean_profit_delta": median(mean_profit),
            "median_q1_profit_delta": median(q1_profit),
            "median_pepper_delta": median(pepper),
            "median_osmium_delta": median(osmium),
            "q1_mean_profit_delta": q1_like(mean_profit),
        }

    local_total_scales: List[float] = []
    local_osmium_scales: List[float] = []
    local_pepper_leaks: List[float] = []
    for case in non_anchor:
        local = case["local_summary"]
        official = case["official_delta_vs_anchor"]
        if abs(local["mean_local_total_delta"]) > 1e-9:
            local_total_scales.append(official["mean_profit_delta"] / local["mean_local_total_delta"])
        if abs(local["mean_local_calibrated_osmium_delta"]) > 1e-9:
            local_osmium_scales.append(official["mean_osmium_delta"] / local["mean_local_calibrated_osmium_delta"])
        if local["pepper_drift_max"] == 0.0:
            local_pepper_leaks.append(official["mean_pepper_delta"])

    return {
        "by_round1_state": {key: summarize_group(value) for key, value in by_round1.items()},
        "by_carry_bucket": {key: summarize_group(value) for key, value in by_carry.items()},
        "empirical_scales": {
            "mean_profit_scale_median": median(local_total_scales),
            "mean_profit_scale_q1": q1_like(local_total_scales),
            "mean_osmium_scale_median": median(local_osmium_scales),
            "mean_osmium_scale_q1": q1_like(local_osmium_scales),
            "pepper_leak_when_local_zero_median": median(local_pepper_leaks),
            "pepper_leak_when_local_zero_q1": q1_like(local_pepper_leaks),
        },
    }


def calibrated_pending_view(pending_case: Dict, known_cases: List[Dict], patterns: Dict) -> Dict:
    local = pending_case["local_summary"]
    scales = patterns["empirical_scales"]
    calibrated_profit = local["mean_local_total_delta"] * scales.get("mean_profit_scale_q1", 0.0)
    calibrated_osmium = local["mean_local_calibrated_osmium_delta"] * scales.get("mean_osmium_scale_q1", 0.0)
    pepper_leak = scales.get("pepper_leak_when_local_zero_median", 0.0) if local["pepper_drift_max"] == 0.0 else 0.0
    risk_flags: List[str] = []
    if local["round1_state"] == "reject":
        risk_flags.append("round1_reject_state")
    elif local["round1_state"] == "human":
        risk_flags.append("round1_human_state")
    if local["worst_local_dd_delta"] > 0.0:
        risk_flags.append("positive_local_dd_delta")
    if local["max_osmium_carry_share"] > 0.20:
        risk_flags.append("carry_share_above_0.20")
    if local["locality_fail_count"] > 0:
        risk_flags.append("locality_fail")
    return {
        "nearest_official_analogs": nearest_analogs(pending_case, known_cases),
        "conservative_calibrated_mean_profit_delta": calibrated_profit,
        "conservative_calibrated_mean_osmium_delta": calibrated_osmium,
        "historical_pepper_leak_penalty": pepper_leak,
        "risk_flags": risk_flags,
    }


def main() -> None:
    args = parse_args()

    anchor_summary = load_official_summary(GENERATED / "official_batch_anchor.json")
    known_cases_output: List[Dict] = []
    for case in KNOWN_CASES:
        local_summary = summarize_local_case(case["local_artifacts"])
        official_summary = load_official_summary(case["official_batch"])
        known_cases_output.append(
            {
                "case_id": case["case_id"],
                "label": case["label"],
                "official_batch": str(case["official_batch"]),
                "local_summary": local_summary,
                "official_summary": official_summary,
                "official_delta_vs_anchor": official_delta(official_summary, anchor_summary),
            }
        )

    patterns = summarize_patterns(known_cases_output)

    pending_cases_output: List[Dict] = []
    for case in PENDING_CASES:
        local_summary = summarize_local_case(case["local_artifacts"])
        pending = {
            "case_id": case["case_id"],
            "label": case["label"],
            "local_summary": local_summary,
        }
        pending["calibrated_view"] = calibrated_pending_view(pending, known_cases_output, patterns)
        pending_cases_output.append(pending)

    output = {
        "metadata": {
            "known_case_count": len(known_cases_output),
            "pending_case_count": len(pending_cases_output),
        },
        "anchor_official_summary": anchor_summary,
        "known_cases": known_cases_output,
        "aggregate_patterns": patterns,
        "pending_cases": pending_cases_output,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote local-official calibration report to {args.output}")


if __name__ == "__main__":
    main()
