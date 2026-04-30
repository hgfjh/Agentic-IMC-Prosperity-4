import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ROOT / "tasks" / "generated"

ROUND_AWARE_DEFAULT = GENERATED / "round_aware_lane_full_v1.json"

KNOWN_OFFICIAL_CASES = [
    {
        "case_id": "anchor_reference",
        "local_label": "anchor_reference",
        "official_batch": GENERATED / "official_batch_anchor.json",
        "family": "winner",
    },
    {
        "case_id": "old_anchor_family",
        "local_label": "old_anchor_family",
        "official_batch": GENERATED / "official_batch_old_anchor_family.json",
        "family": "hidden_leak",
    },
    {
        "case_id": "rejected_reserve",
        "local_label": "rejected_reserve",
        "official_batch": GENERATED / "official_batch_rejected_reserve.json",
        "family": "hidden_leak",
    },
    {
        "case_id": "ultra_batch_a",
        "local_label": "osmium_stable_passive_lean_ultra",
        "official_batch": GENERATED / "official_batch_310829_311008.json",
        "family": "mixed_positive",
    },
    {
        "case_id": "ultra_batch_b",
        "local_label": "osmium_stable_passive_lean_ultra",
        "official_batch": GENERATED / "official_batch_311280_311431.json",
        "family": "loser_positive",
    },
    {
        "case_id": "clip_batch",
        "local_label": "official_clip_family",
        "official_batch": GENERATED / "official_batch_320043_320635.json",
        "family": "loser_positive",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare top round-aware portable survivors against official-known patterns.")
    parser.add_argument(
        "--round-aware",
        type=Path,
        default=ROUND_AWARE_DEFAULT,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=GENERATED / "round_aware_official_pattern_report.json",
    )
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def official_summary(path: Path) -> Dict:
    return load_json(path)["summary"]


def feature_map(report: Dict) -> Dict[str, float]:
    round1 = report["round_summaries"]["ROUND_1"]
    round2 = report["round_summaries"]["ROUND_2"]
    return {
        "round1_worst_total": float(round1["worst_total_pnl_delta"]),
        "round1_worst_q1": float(round1["worst_q1_total_pnl_delta"]),
        "round1_worst_dd": float(round1["worst_max_drawdown_delta"]),
        "round1_carry": float(round1["osmium_carry_burden"]),
        "round1_mean_osmium": float(round1["mean_osmium_pnl_delta"]),
        "round1_robust_frac": float(round1["robust_positive_lane_count"]) / max(1.0, float(round1["lane_count"])),
        "round2_worst_total": float(round2["worst_total_pnl_delta"]),
        "round2_worst_q1": float(round2["worst_q1_total_pnl_delta"]),
        "round2_worst_dd": float(round2["worst_max_drawdown_delta"]),
        "round2_carry": float(round2["osmium_carry_burden"]),
        "round2_mean_osmium": float(round2["mean_osmium_pnl_delta"]),
        "round2_robust_frac": float(round2["robust_positive_lane_count"]) / max(1.0, float(round2["lane_count"])),
    }


FEATURE_WEIGHTS = {
    "round1_worst_total": 1.2,
    "round1_worst_q1": 1.4,
    "round1_worst_dd": 1.0,
    "round1_carry": 1.8,
    "round1_mean_osmium": 0.8,
    "round1_robust_frac": 1.0,
    "round2_worst_total": 1.2,
    "round2_worst_q1": 1.4,
    "round2_worst_dd": 1.0,
    "round2_carry": 1.8,
    "round2_mean_osmium": 0.8,
    "round2_robust_frac": 1.0,
}


def l1_distance(left: Dict[str, float], right: Dict[str, float], scales: Dict[str, float]) -> float:
    distance = 0.0
    for key, weight in FEATURE_WEIGHTS.items():
        scale = max(1.0, scales[key])
        distance += weight * abs(left[key] - right[key]) / scale
    return distance


def median(values: List[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[len(ordered) // 2]


def q1_like(values: List[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, min(len(ordered) - 1, len(ordered) // 4))]


def case_signature(report: Dict) -> str:
    payload = json.dumps(report["round_summaries"], sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def build_known_cases(round_reports: Dict[str, Dict]) -> Tuple[List[Dict], Dict]:
    anchor = official_summary(GENERATED / "official_batch_anchor.json")
    known: List[Dict] = []
    for case in KNOWN_OFFICIAL_CASES:
        report = round_reports[case["local_label"]]
        summary = official_summary(case["official_batch"])
        known.append(
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "local_label": case["local_label"],
                "local_features": feature_map(report),
                "official_summary": summary,
                "official_delta_vs_anchor": {
                    "mean_profit_delta": summary["mean_profit"] - anchor["mean_profit"],
                    "median_profit_delta": summary["median_profit"] - anchor["median_profit"],
                    "q1_profit_delta": summary["q1_like_profit"] - anchor["q1_like_profit"],
                    "mean_pepper_delta": summary["mean_pepper_pnl"] - anchor["mean_pepper_pnl"],
                    "mean_osmium_delta": summary["mean_osmium_pnl"] - anchor["mean_osmium_pnl"],
                    "mean_dd_delta": summary["mean_max_drawdown"] - anchor["mean_max_drawdown"],
                },
            }
        )
    return known, anchor


def feature_scales(cases: List[Dict], survivors: List[Dict]) -> Dict[str, float]:
    scales: Dict[str, float] = {}
    all_rows = [case["local_features"] for case in cases] + [feature_map(row) for row in survivors]
    for key in FEATURE_WEIGHTS:
        values = [abs(row[key]) for row in all_rows]
        scales[key] = max(values) if values else 1.0
    return scales


def centroid(cases: List[Dict]) -> Dict[str, float]:
    if not cases:
        return {key: 0.0 for key in FEATURE_WEIGHTS}
    return {
        key: sum(case["local_features"][key] for case in cases) / len(cases)
        for key in FEATURE_WEIGHTS
    }


def calibration_patterns(known_cases: List[Dict]) -> Dict[str, float]:
    mixed_cases = [case for case in known_cases if case["family"] == "mixed_positive"]
    loser_positive = [case for case in known_cases if case["family"] == "loser_positive"]
    hidden_leak = [case for case in known_cases if case["family"] == "hidden_leak"]

    def osmium_scale(cases: List[Dict]) -> List[float]:
        scales: List[float] = []
        for case in cases:
            local_round2 = case["local_features"]["round2_mean_osmium"]
            official_osmium = case["official_delta_vs_anchor"]["mean_osmium_delta"]
            if abs(local_round2) > 1e-9:
                scales.append(official_osmium / local_round2)
        return scales

    return {
        "mixed_scale": median(osmium_scale(mixed_cases)),
        "loser_scale_median": median(osmium_scale(loser_positive)),
        "loser_scale_q1": q1_like(osmium_scale(loser_positive)),
        "mixed_pepper_delta": median([case["official_delta_vs_anchor"]["mean_pepper_delta"] for case in mixed_cases]),
        "loser_pepper_delta_median": median(
            [case["official_delta_vs_anchor"]["mean_pepper_delta"] for case in loser_positive]
        ),
        "loser_pepper_delta_q1": q1_like(
            [case["official_delta_vs_anchor"]["mean_pepper_delta"] for case in loser_positive]
        ),
        "hidden_leak_pepper_delta_median": median(
            [case["official_delta_vs_anchor"]["mean_pepper_delta"] for case in hidden_leak]
        ),
    }


def survivor_view(
    report: Dict,
    known_cases: List[Dict],
    scales: Dict[str, float],
    centroids: Dict[str, Dict[str, float]],
    patterns: Dict[str, float],
) -> Dict:
    local_features = feature_map(report)
    nearest = sorted(
        (
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "distance": l1_distance(local_features, case["local_features"], scales),
                "official_delta_vs_anchor": case["official_delta_vs_anchor"],
            }
            for case in known_cases
        ),
        key=lambda item: item["distance"],
    )[:4]
    nearest_positive = sorted(
        (
            {
                "case_id": case["case_id"],
                "family": case["family"],
                "distance": l1_distance(local_features, case["local_features"], scales),
                "official_delta_vs_anchor": case["official_delta_vs_anchor"],
            }
            for case in known_cases
            if case["family"] in {"mixed_positive", "loser_positive"}
        ),
        key=lambda item: item["distance"],
    )[:3]

    dist_winner = l1_distance(local_features, centroids["winner"], scales)
    dist_mixed = l1_distance(local_features, centroids["mixed_positive"], scales)
    dist_loser = l1_distance(local_features, centroids["loser_positive"], scales)
    dist_hidden = l1_distance(local_features, centroids["hidden_leak"], scales)

    round2_mean_osmium = local_features["round2_mean_osmium"]
    mixed_like_profit_delta = round2_mean_osmium * patterns["mixed_scale"] + patterns["mixed_pepper_delta"]
    loser_like_profit_delta = round2_mean_osmium * patterns["loser_scale_q1"] + patterns["loser_pepper_delta_q1"]
    hidden_leak_like_profit_delta = round2_mean_osmium * patterns["loser_scale_q1"] + patterns["hidden_leak_pepper_delta_median"]

    risk_flags: List[str] = []
    if report["round_summaries"]["ROUND_1"]["osmium_carry_burden"] > 0.15:
        risk_flags.append("round1_carry_above_0.15")
    if report["round_summaries"]["ROUND_2"]["osmium_carry_burden"] > 0.10:
        risk_flags.append("round2_carry_above_0.10")
    if mixed_like_profit_delta < 0.0:
        risk_flags.append("negative_mixed_like_profit_delta")
    if loser_like_profit_delta < 0.0:
        risk_flags.append("negative_loser_like_profit_delta")
    if dist_loser <= dist_winner:
        risk_flags.append("closer_to_loser_than_winner")

    if loser_like_profit_delta >= 0.0:
        recommendation = "candidate_for_official_batch"
    elif mixed_like_profit_delta >= 0.0:
        recommendation = "needs_human_review"
    else:
        recommendation = "hold_local_only"

    return {
        "label": report["label"],
        "path": report["path"],
        "signature": case_signature(report),
        "local_features": local_features,
        "nearest_known_cases": nearest,
        "nearest_positive_known_cases": nearest_positive,
        "distance_to_winner_centroid": dist_winner,
        "distance_to_mixed_centroid": dist_mixed,
        "distance_to_loser_centroid": dist_loser,
        "distance_to_hidden_leak_centroid": dist_hidden,
        "calibrated_scenarios": {
            "mixed_like_mean_profit_delta": mixed_like_profit_delta,
            "loser_like_mean_profit_delta": loser_like_profit_delta,
            "hidden_leak_like_mean_profit_delta": hidden_leak_like_profit_delta,
            "historical_mixed_pepper_delta": patterns["mixed_pepper_delta"],
            "historical_loser_pepper_delta_q1": patterns["loser_pepper_delta_q1"],
            "historical_hidden_leak_pepper_delta_median": patterns["hidden_leak_pepper_delta_median"],
        },
        "risk_flags": risk_flags,
        "recommendation": recommendation,
    }


def main() -> None:
    args = parse_args()
    payload = load_json(args.round_aware)
    reports = payload["candidate_reports"]
    by_label = {row["label"]: row for row in reports}

    portable = [
        row
        for row in reports
        if row["recommendation"]["verdict"] == "portable_upgrade"
    ]

    known_cases, anchor = build_known_cases(by_label)
    scales = feature_scales(known_cases, portable)
    centroids = {
        family: centroid([case for case in known_cases if case["family"] == family])
        for family in ["winner", "mixed_positive", "loser_positive", "hidden_leak"]
    }
    patterns = calibration_patterns(known_cases)

    survivor_rows = [survivor_view(row, known_cases, scales, centroids, patterns) for row in portable]
    survivor_rows.sort(
        key=lambda row: (
            row["calibrated_scenarios"]["loser_like_mean_profit_delta"],
            row["calibrated_scenarios"]["mixed_like_mean_profit_delta"],
            row["distance_to_loser_centroid"],
        ),
        reverse=True,
    )

    duplicate_groups: Dict[str, List[str]] = {}
    for row in survivor_rows:
        duplicate_groups.setdefault(row["signature"], []).append(row["label"])
    duplicate_groups = {key: value for key, value in duplicate_groups.items() if len(value) > 1}

    output = {
        "metadata": {
            "round_aware_source": str(args.round_aware),
            "portable_survivor_count": len(survivor_rows),
            "official_known_case_count": len(known_cases),
        },
        "anchor_official_summary": anchor,
        "official_known_cases": known_cases,
        "calibration_patterns": patterns,
        "duplicate_signature_groups": duplicate_groups,
        "portable_survivors_ranked": survivor_rows,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"Wrote round-aware official pattern report to {args.output}")


if __name__ == "__main__":
    main()
