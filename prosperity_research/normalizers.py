from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

DEFAULT_FOCUS_PRODUCT = "ASH_COATED_OSMIUM"
PEPPER_PRODUCT = "INTARIAN_PEPPER_ROOT"
RESTORE_PASS_VERDICTS = {"eligible_for_official_batch", "needs_human_review", "self_check_pass"}


def normalize_offline_approval_bundle(bundle: Dict[str, Any]) -> Dict[str, Any]:
    normalized = deepcopy(bundle)
    metadata = normalized.setdefault("metadata", {})
    recommendation = normalized.setdefault("recommendation", {})

    if "strongest_target_bucket" not in recommendation and "strongest_osmium_bucket" in recommendation:
        recommendation["strongest_target_bucket"] = recommendation.get("strongest_osmium_bucket", {})
    if "worst_other_bucket" not in recommendation and "worst_pepper_bucket" in recommendation:
        recommendation["worst_other_bucket"] = recommendation.get("worst_pepper_bucket", {})

    if "focus_product" not in recommendation:
        recommendation["focus_product"] = metadata.get("focus_product") or _infer_focus_product(recommendation)

    locality = recommendation.get("locality", {})
    if not isinstance(locality, dict):
        locality = {}
    recommendation["locality"] = {"locality_pass": locality.get("locality_pass", True)}
    return normalized


def normalize_diversified_suite(suite: Dict[str, Any]) -> Dict[str, Any]:
    normalized = deepcopy(suite)
    profile_outputs = normalized.setdefault("profile_outputs", {})
    for profile, output in list(profile_outputs.items()):
        profile_outputs[profile] = normalize_offline_approval_bundle(output)

    suite_summary = normalized.setdefault("suite_summary", {})
    if "containment_fail_profiles" not in suite_summary:
        suite_summary["containment_fail_profiles"] = suite_summary.get("pepper_damage_profiles", [])
    for key in (
        "eligible_profiles",
        "human_review_profiles",
        "indistinguishable_profiles",
        "material_effect_profiles",
        "reject_profiles",
        "containment_fail_profiles",
    ):
        suite_summary.setdefault(key, [])
    suite_summary.setdefault("reasons", [])
    suite_summary.setdefault("verdict", "reject_local")
    suite_summary.setdefault("verdict_counts", {})
    return normalized


def normalize_idea_library_artifact(
    artifact: Dict[str, Any],
    default_focus_product: str = DEFAULT_FOCUS_PRODUCT,
) -> Dict[str, Any]:
    normalized = deepcopy(artifact)
    metadata = normalized.setdefault("metadata", {})
    metadata.setdefault("focus_product", default_focus_product)
    rows = normalized.get("ranked_candidates", [])
    normalized_rows = [normalize_idea_library_row(row, metadata.get("focus_product", default_focus_product)) for row in rows]
    normalized["ranked_candidates"] = normalized_rows
    if normalized_rows and not normalized.get("best_candidate"):
        normalized["best_candidate"] = normalized_rows[0]
    return normalized


def normalize_idea_library_row(row: Dict[str, Any], default_focus_product: str) -> Dict[str, Any]:
    normalized = deepcopy(row)
    normalized.setdefault("suite_reasons", [])
    normalized.setdefault("suite_verdict", "reject_local")
    normalized.setdefault("restore_verdict", "unknown")
    normalized.setdefault("restore_pass", normalized.get("restore_verdict") in RESTORE_PASS_VERDICTS)
    normalized.setdefault("pepper_clean", False)
    normalized.setdefault("locality_pass", True)
    normalized.setdefault("kind", "candidate")
    normalized.setdefault("thesis", normalized.get("label", "candidate"))

    if "path" not in normalized and "candidate_path" in normalized:
        normalized["path"] = normalized["candidate_path"]

    iid = normalized.get("iid", {})
    sticky = normalized.get("sticky", {})
    restore_masked = normalized.get("restore_masked", {})
    focus_product = (
        normalized.get("focus_product")
        or _infer_row_focus_product(iid, sticky, default_focus_product)
        or default_focus_product
    )
    normalized["focus_product"] = focus_product

    if "restore_verdict" not in row:
        normalized["restore_verdict"] = "self_check_pass" if restore_masked.get("verdict_rank") == 3 else "reject_local"
    normalized["restore_pass"] = normalized["restore_pass"] or normalized.get("restore_verdict") in RESTORE_PASS_VERDICTS

    normalized.setdefault("min_median_total_pnl_delta", _safe_min(iid.get("median_total_pnl_delta"), sticky.get("median_total_pnl_delta")))
    normalized.setdefault("min_q1_total_pnl_delta", _safe_min(iid.get("q1_total_pnl_delta"), sticky.get("q1_total_pnl_delta")))
    normalized.setdefault("worst_median_max_drawdown_delta", _safe_max(iid.get("median_max_drawdown_delta"), sticky.get("median_max_drawdown_delta")))
    return normalized


def normalize_round_aware_artifact(artifact: Dict[str, Any]) -> Dict[str, Any]:
    normalized = deepcopy(artifact)
    normalized.setdefault("metadata", {})
    reports = []
    for report in normalized.get("candidate_reports", []):
        item = deepcopy(report)
        item.setdefault("recommendation", {"verdict": "reject_local", "reasons": []})
        item.setdefault("round_summaries", {})
        item.setdefault("lanes", [])
        reports.append(item)
    normalized["candidate_reports"] = reports
    return normalized


def merge_round_aware_artifacts(
    *artifacts: Dict[str, Any],
    source_artifacts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    normalized_inputs = [normalize_round_aware_artifact(artifact) for artifact in artifacts if artifact]
    if not normalized_inputs:
        return normalize_round_aware_artifact({})

    merged = deepcopy(normalized_inputs[-1])
    latest_metadata = deepcopy(merged.get("metadata", {}))
    report_by_label: Dict[str, Dict[str, Any]] = {}
    report_order: List[str] = []
    selected_candidates: List[str] = []
    source_paths: List[str] = []
    total_budget_seconds = 0.0
    elapsed_seconds = 0.0

    for index, artifact in enumerate(normalized_inputs):
        metadata = artifact.get("metadata", {})
        if metadata:
            latest_metadata.update(metadata)
        for source_path in list(metadata.get("source_artifacts", [])):
            value = str(source_path).strip()
            if value and value not in source_paths:
                source_paths.append(value)
        if source_artifacts and index < len(source_artifacts):
            value = str(source_artifacts[index]).strip()
            if value and value not in source_paths:
                source_paths.append(value)
        for label in list(metadata.get("selected_candidates", [])):
            value = str(label).strip()
            if value and value not in selected_candidates:
                selected_candidates.append(value)
        total_budget_seconds += float(metadata.get("total_budget_seconds", 0.0) or 0.0)
        elapsed_seconds += float(metadata.get("elapsed_seconds", 0.0) or 0.0)
        for report in artifact.get("candidate_reports", []):
            label = str(report.get("label", "")).strip()
            if not label:
                continue
            if label not in report_order:
                report_order.append(label)
            report_by_label[label] = deepcopy(report)

    merged["candidate_reports"] = [report_by_label[label] for label in report_order if label in report_by_label]
    latest_metadata["selected_candidates"] = selected_candidates
    latest_metadata["aborted_candidates"] = [label for label in selected_candidates if label not in report_by_label]
    if source_paths:
        latest_metadata["source_artifacts"] = source_paths
    if total_budget_seconds > 0.0:
        latest_metadata["total_budget_seconds"] = total_budget_seconds
    if elapsed_seconds > 0.0:
        latest_metadata["elapsed_seconds"] = elapsed_seconds
    merged["metadata"] = latest_metadata
    return merged


def normalize_official_batch_artifact(artifact: Dict[str, Any]) -> Dict[str, Any]:
    normalized = deepcopy(artifact)
    normalized.setdefault("metadata", {})
    normalized.setdefault("runs", [])
    summary = normalized.setdefault("summary", {})
    summary.setdefault("median_profit", 0.0)
    summary.setdefault("q1_like_profit", 0.0)
    summary.setdefault("median_max_drawdown", 0.0)
    summary.setdefault("mean_profit", 0.0)
    summary.setdefault("min_profit", 0.0)
    return normalized


def summarize_round_aware(artifact: Dict[str, Any]) -> Dict[str, Any]:
    reports = artifact.get("candidate_reports", [])
    verdict_counts: Dict[str, int] = {}
    top_verdicts: Dict[str, str] = {}
    for report in reports:
        verdict = report.get("recommendation", {}).get("verdict", "reject_local")
        verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
        top_verdicts[report.get("label", "unknown")] = verdict
    return {
        "candidate_count": len(reports),
        "verdict_counts": verdict_counts,
        "top_verdicts": top_verdicts,
    }


def summarize_official_batch(artifact: Dict[str, Any]) -> Dict[str, Any]:
    summary = artifact.get("summary", {})
    return {
        "run_count": len(artifact.get("runs", [])),
        "median_profit": summary.get("median_profit", 0.0),
        "q1_like_profit": summary.get("q1_like_profit", 0.0),
        "median_max_drawdown": summary.get("median_max_drawdown", 0.0),
        "min_profit": summary.get("min_profit", 0.0),
    }


def _infer_focus_product(recommendation: Dict[str, Any]) -> str:
    if recommendation.get("pepper_diff_rate", 0.0) > recommendation.get("osmium_diff_rate", 0.0):
        return PEPPER_PRODUCT
    return DEFAULT_FOCUS_PRODUCT


def _infer_row_focus_product(iid: Dict[str, Any], sticky: Dict[str, Any], default_focus_product: str) -> str:
    pepper = max(iid.get("pepper_diff_rate", 0.0), sticky.get("pepper_diff_rate", 0.0))
    osmium = max(iid.get("osmium_diff_rate", 0.0), sticky.get("osmium_diff_rate", 0.0))
    if pepper > osmium:
        return PEPPER_PRODUCT
    if osmium > pepper:
        return DEFAULT_FOCUS_PRODUCT
    return default_focus_product


def _safe_min(*values: Optional[float]) -> float:
    filtered = [float(value) for value in values if value is not None]
    return min(filtered) if filtered else 0.0


def _safe_max(*values: Optional[float]) -> float:
    filtered = [float(value) for value in values if value is not None]
    return max(filtered) if filtered else 0.0
