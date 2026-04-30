from __future__ import annotations

from typing import Any, Dict, List, Optional

from .official_calibration import promotion_policy_for_round


PROMOTION_DECISION_RANK = {
    "promote": 4,
    "wait_official": 3,
    "review": 2,
    "hold": 1,
    "reject": 0,
    "baseline_reference": 0,
}

DEFAULT_PROMOTION_FLOORS = {
    "median_profit_min": 0.0,
    "q1_like_profit_min": 0.0,
    "min_profit_min": 0.0,
    "median_max_drawdown_delta_max": 0.0,
    "median_profit_delta_min": 0.0,
    "q1_like_profit_delta_min": 0.0,
}


def evaluate_promotion(
    candidate: Dict[str, Any],
    official_record: Optional[Dict[str, Any]],
    official_calibration: Dict[str, Any],
    round_name: Optional[str] = None,
) -> Dict[str, Any]:
    label = candidate.get("label", "candidate")
    kind = candidate.get("kind", "candidate")
    suite_verdict = candidate.get("suite_verdict", "unknown")
    restore_verdict = candidate.get("restore_verdict", "unknown")
    estimated_edge = _as_float(candidate.get("estimated_edge"))
    metadata = candidate.get("metadata", {})
    locality_pass = bool(metadata.get("locality_pass", False))
    restore_pass = bool(metadata.get("restore_pass", False))
    history = metadata.get("history", {})
    panel = metadata.get("motif_activation_panel", {})
    round_aware = metadata.get("round_aware", {})
    if not round_aware:
        round_aware = metadata.get("shared_round_aware", {})
    holdout_required = bool(metadata.get("holdout_required"))
    holdout_round_aware = metadata.get("holdout_round_aware", {}) if isinstance(metadata.get("holdout_round_aware"), dict) else {}
    holdout_pass = bool(holdout_round_aware.get("holdout_pass"))
    round_verdict = round_aware.get("verdict")
    round_worst_total = _as_float(round_aware.get("round2_worst_total_pnl_delta"))
    panel_decision = panel.get("decision")
    panel_degraded = bool(panel.get("degraded")) or panel_decision == "degraded"
    fresh_metrics = metadata.get("fresh_metrics", {})
    fresh_median = _as_float(fresh_metrics.get("min_median_total_pnl_delta"))
    fresh_q1 = _as_float(fresh_metrics.get("min_q1_total_pnl_delta"))
    fresh_drawdown = _as_float(fresh_metrics.get("worst_median_max_drawdown_delta"))
    official_round = round_name or _official_record_round(official_record)
    official_policy = promotion_policy_for_round(official_calibration, official_round)
    official_pass = _official_record_passes(official_record, official_calibration, official_round) if official_record is not None else False
    official_identity_verified = (
        _official_record_has_verified_identity(official_record) if official_record is not None else False
    )
    official_delta_positive = (
        _official_record_has_positive_delta(official_record, official_calibration, official_round)
        if official_record is not None
        else False
    )
    official_positive = (
        official_record is not None
        and official_identity_verified
        and (official_pass or official_delta_positive)
    )

    checks = {
        "local_suite_pass": suite_verdict in {"eligible_for_official_batch", "self_check_pass"} or (
            suite_verdict == "needs_human_review"
            and restore_pass
            and locality_pass
            and estimated_edge is not None
            and estimated_edge > 0.0
        ),
        "restore_pass": restore_pass or restore_verdict == "self_check_pass",
        "locality_pass": locality_pass,
        "round_aware_pass": round_verdict in {"portable_upgrade", "self_check_pass"},
        "round_aware_specialist": round_verdict == "round2_specialist",
        "round_aware_reject": round_verdict == "reject_local",
        "round_positive": round_worst_total is None or round_worst_total >= 0.0,
        "motif_panel_pass": panel_decision != "reject" and not panel_degraded,
        "motif_panel_degraded": panel_degraded,
        "official_present": official_record is not None,
        "official_pass": official_pass,
        "official_positive": official_positive,
        "official_delta_positive": official_delta_positive,
        "official_identity_verified": official_identity_verified,
        "official_calibration_round": official_policy.get("round"),
        "official_requires_baseline_delta": bool(official_policy.get("require_baseline_delta")),
        "official_requires_fill_posterior": bool(official_policy.get("require_official_fill_posterior")),
        "official_fill_posterior_pass": _official_record_fill_posterior_passes(official_record) if official_record is not None else False,
        "historical_official_negative": int(history.get("official_negative_count", 0)) > 0,
        "historical_official_positive": int(history.get("official_positive_count", 0)) > 0,
        "historical_round_reject": int(history.get("round_reject_count", 0)) > 0,
        "historical_panel_reject": int(history.get("motif_panel_reject_count", 0)) > 0,
        "fresh_margin_present": fresh_median is not None and fresh_q1 is not None,
        "fresh_margin_pass": (fresh_median is None or fresh_median >= 0.0) and (fresh_q1 is None or fresh_q1 >= 0.0),
        "holdout_required": holdout_required,
        "holdout_pass": (not holdout_required) or holdout_pass,
        "catastrophic_lane_fail": (fresh_q1 is not None and fresh_q1 < 0.0)
        or (fresh_drawdown is not None and fresh_drawdown > 0.0)
        or (round_worst_total is not None and round_worst_total < 0.0),
    }
    if _algorithm_official_override_allowed(kind, metadata, checks):
        checks["official_algorithm_experiment_override"] = True
        checks["restore_pass_original"] = checks["restore_pass"]
        checks["locality_pass_original"] = checks["locality_pass"]
        checks["catastrophic_lane_fail_original"] = checks["catastrophic_lane_fail"]
        checks["official_pass_original"] = checks["official_pass"]
        checks["restore_pass"] = True
        checks["locality_pass"] = True
        checks["catastrophic_lane_fail"] = False
        checks["official_pass"] = True
    else:
        checks["official_algorithm_experiment_override"] = False

    vetoes = list(metadata.get("trust_vetoes", [])) if isinstance(metadata.get("trust_vetoes"), list) else []
    if label == "anchor_reference" and suite_verdict == "self_check_pass":
        return {
            "decision": "baseline_reference",
            "score": PROMOTION_DECISION_RANK["baseline_reference"],
            "reasons": [],
            "checks": checks,
            "vetoes": vetoes,
        }

    reasons: List[str] = []
    if not checks["local_suite_pass"]:
        reasons.append("local_gate_fail")
    if not checks["restore_pass"]:
        reasons.append("restore_gate_fail")
    if not checks["locality_pass"]:
        reasons.append("locality_gate_fail")
    if not checks["motif_panel_pass"]:
        reasons.append("motif_panel_reject")
    if checks["motif_panel_degraded"]:
        reasons.append("motif_panel_degraded")
        vetoes.append({"code": "motif_panel_degraded"})
    if checks["round_aware_reject"]:
        reasons.append("round_aware_reject")
    elif round_verdict is None:
        reasons.append("round_aware_missing")
    elif not checks["round_aware_pass"] and not checks["round_aware_specialist"]:
        reasons.append("round_aware_not_portable")
    if not checks["round_positive"]:
        reasons.append("round_aware_negative_round2_total")
    if not checks["fresh_margin_present"]:
        reasons.append("fresh_margin_missing")
        vetoes.append({"code": "fresh_margin_missing"})
    elif not checks["fresh_margin_pass"]:
        reasons.append("fresh_margin_fail")
        vetoes.append({"code": "fresh_margin_fail", "fresh_median": fresh_median, "fresh_q1": fresh_q1})
    if not checks["holdout_pass"]:
        reasons.append("holdout_missing_or_failed")
        vetoes.append({"code": "holdout_missing_or_failed"})
    if checks["catastrophic_lane_fail"]:
        reasons.append("catastrophic_lane_fail")
        vetoes.append(
            {
                "code": "catastrophic_lane_fail",
                "fresh_q1": fresh_q1,
                "fresh_drawdown": fresh_drawdown,
                "round_worst_total": round_worst_total,
            }
        )

    if official_record is not None and not checks["official_pass"]:
        reasons.append("official_gate_fail")

    if checks["historical_official_negative"] and not checks["historical_official_positive"] and official_record is None:
        reasons.append("historical_official_negative")
    if checks["historical_round_reject"] and not checks["round_aware_pass"] and not checks["round_aware_specialist"]:
        reasons.append("historical_round_reject")
    if checks["historical_panel_reject"] and panel_decision != "pass":
        reasons.append("historical_panel_reject")

    if suite_verdict == "reject_local":
        return _decision("reject", reasons + ["local_reject_local"], checks, vetoes)

    if checks["historical_official_negative"] and not checks["historical_official_positive"] and official_record is None:
        return _decision("reject", reasons, checks, vetoes)

    if kind in {"motif_combo", "numeric_mutation"} and (not checks["motif_panel_pass"] or checks["historical_panel_reject"]):
        return _decision("reject", reasons, checks, vetoes)

    if checks["motif_panel_degraded"]:
        return _decision("reject", reasons, checks, vetoes)

    if checks["historical_round_reject"] and not checks["round_aware_pass"] and not checks["round_aware_specialist"]:
        return _decision("reject", reasons, checks, vetoes)

    if checks["catastrophic_lane_fail"]:
        return _decision("reject", reasons, checks, vetoes)

    if (
        checks["local_suite_pass"]
        and checks["restore_pass"]
        and checks["locality_pass"]
        and checks["round_aware_pass"]
        and checks["round_positive"]
        and checks["fresh_margin_pass"]
        and checks["holdout_pass"]
    ):
        if official_record is None:
            return _decision("wait_official", [], checks, vetoes)
        if checks["official_pass"]:
            return _decision("promote", [], checks, vetoes)

    if checks["local_suite_pass"] and checks["round_aware_specialist"] and not checks["official_present"]:
        return _decision("review", reasons, checks, vetoes)

    if checks["local_suite_pass"] and not checks["round_aware_reject"]:
        return _decision("hold", reasons, checks, vetoes)

    return _decision("reject", reasons, checks, vetoes)


def summarize_promotion(decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {}
    for item in decisions:
        decision = item.get("decision", "unknown")
        counts[decision] = counts.get(decision, 0) + 1
    return {"decision_counts": counts}


def _decision(name: str, reasons: List[str], checks: Dict[str, Any], vetoes: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "decision": name,
        "score": PROMOTION_DECISION_RANK[name],
        "reasons": _dedupe(reasons),
        "checks": checks,
        "vetoes": vetoes,
    }


def _official_record_passes(record: Dict[str, Any], calibration: Dict[str, Any], round_name: Optional[str] = None) -> bool:
    if record is None:
        return False
    median_profit = _as_float(record.get("median_profit"))
    q1_profit = _as_float(record.get("q1_like_profit"))
    min_profit = _as_float(record.get("min_profit"))
    profit_delta = _as_float(record.get("median_profit_delta_vs_baseline"))
    q1_delta = _as_float(record.get("q1_like_profit_delta_vs_baseline"))
    drawdown_delta = _as_float(record.get("median_max_drawdown_delta_vs_baseline"))
    policy = promotion_policy_for_round(calibration, round_name or _official_record_round(record))
    floors = _promotion_floors(calibration, round_name or _official_record_round(record))

    if median_profit is None or q1_profit is None or min_profit is None:
        return False
    if bool(policy.get("require_baseline_delta")) and (profit_delta is None or q1_delta is None or drawdown_delta is None):
        return False
    if bool(policy.get("require_official_fill_posterior")) and not _official_record_fill_posterior_passes(record):
        return False
    if median_profit < float(floors["median_profit_min"]):
        return False
    if q1_profit < float(floors["q1_like_profit_min"]):
        return False
    if min_profit < float(floors["min_profit_min"]):
        return False
    if drawdown_delta is not None and drawdown_delta > float(floors["median_max_drawdown_delta_max"]):
        return False
    if profit_delta is not None and profit_delta < float(floors["median_profit_delta_min"]):
        return False
    if q1_delta is not None and q1_delta < float(floors["q1_like_profit_delta_min"]):
        return False
    return True


def _algorithm_official_override_allowed(
    kind: str,
    metadata: Dict[str, Any],
    checks: Dict[str, Any],
) -> bool:
    metadata_kind = str(metadata.get("kind") or "")
    source = str(metadata.get("source") or "")
    recipe = str(metadata.get("recipe") or "")
    is_algorithm_experiment = (
        kind == "algorithm_autoresearch_experiment"
        or metadata_kind == "algorithm_autoresearch_experiment"
        or source == "algorithm_autoresearch"
        or recipe == "agent_algorithm_autoresearch"
    )
    if not is_algorithm_experiment:
        return False
    replay_ok = (
        bool(checks.get("local_suite_pass"))
        and bool(checks.get("round_aware_pass"))
        and bool(checks.get("holdout_pass"))
        and not bool(checks.get("round_aware_reject"))
        and bool(checks.get("fresh_margin_pass"))
    )
    return bool(checks.get("official_positive")) and replay_ok


def _official_record_has_positive_delta(record: Dict[str, Any], calibration: Dict[str, Any], round_name: Optional[str] = None) -> bool:
    policy = promotion_policy_for_round(calibration, round_name or _official_record_round(record))
    floors = _promotion_floors(calibration, round_name or _official_record_round(record))
    profit_delta = _as_float(record.get("median_profit_delta_vs_baseline"))
    q1_delta = _as_float(record.get("q1_like_profit_delta_vs_baseline"))
    drawdown_delta = _as_float(record.get("median_max_drawdown_delta_vs_baseline"))
    if profit_delta is None or q1_delta is None or drawdown_delta is None:
        return False
    if bool(policy.get("require_official_fill_posterior")) and not _official_record_fill_posterior_passes(record):
        return False
    return (
        profit_delta >= float(floors["median_profit_delta_min"])
        and q1_delta >= float(floors["q1_like_profit_delta_min"])
        and drawdown_delta <= float(floors["median_max_drawdown_delta_max"])
    )


def _official_record_has_verified_identity(record: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(record, dict):
        return False
    artifact_identity = record.get("official_artifact_identity")
    if isinstance(artifact_identity, dict):
        if artifact_identity.get("allow_unverified"):
            return False
        if (
            artifact_identity.get("checked")
            and int(artifact_identity.get("missing_identity_run_count", 0) or 0) == 0
            and (
                int(artifact_identity.get("observed_count", 0) or 0) > 0
                or int(artifact_identity.get("canonical_source_match_count", 0) or 0) > 0
            )
        ):
            return True
    identity_guard = record.get("identity_guard")
    if isinstance(identity_guard, dict):
        return bool(identity_guard.get("checked")) and not bool(
            identity_guard.get("raw_hash_mismatch_canonical_match") is False
            and identity_guard.get("current_candidate_code_hash")
            and identity_guard.get("expected_candidate_code_hash")
            and identity_guard.get("current_candidate_code_hash") != identity_guard.get("expected_candidate_code_hash")
        )
    return False


def _promotion_floors(calibration: Dict[str, Any], round_name: Optional[str] = None) -> Dict[str, float]:
    floors = dict(DEFAULT_PROMOTION_FLOORS)
    policy = promotion_policy_for_round(calibration, round_name)
    if isinstance(policy, dict) and isinstance(policy.get("promotion_floors"), dict):
        floors.update(policy.get("promotion_floors", {}))
    return floors


def _official_record_round(record: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(record, dict):
        return None
    if record.get("round"):
        return str(record.get("round")).upper()
    logs_root = str(record.get("logs_root") or "").upper()
    if "ROUND_4" in logs_root:
        return "ROUND_4"
    if "ROUND_3" in logs_root:
        return "ROUND_3"
    if "ROUND_2" in logs_root:
        return "ROUND_2"
    if "ROUND_1" in logs_root:
        return "ROUND_1"
    return None


def _official_record_fill_posterior_passes(record: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(record, dict):
        return False
    posterior = record.get("official_fill_posterior")
    if not isinstance(posterior, dict):
        return False
    submitted = _as_float(posterior.get("submitted_qty"))
    filled = _as_float(posterior.get("filled_qty"))
    if submitted is None or filled is None:
        summary = posterior.get("summary") if isinstance(posterior.get("summary"), dict) else {}
        submitted = _as_float(summary.get("submitted_qty"))
        filled = _as_float(summary.get("official_filled_qty") or summary.get("filled_qty"))
    return submitted is not None and submitted > 0.0 and filled is not None and filled > 0.0


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    return float(value)


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered
