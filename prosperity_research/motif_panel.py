from __future__ import annotations

import hashlib
import json
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm import ASH_COATED_OSMIUM, INTARIAN_PEPPER_ROOT, MarketSnapshot, ModelOutput
from datamodel import OrderDepth
from scripts.build_cross_round_signal_report import candidate_states
from scripts.replay_utils import build_timeline, load_trader_class

from .candidate_registry import CandidateSpec, candidate_metadata_for_path, load_candidate_registry

DEFAULT_SIGNAL_REPORT = ROOT / "tasks" / "generated" / "cross_round_signal_report.json"
DEFAULT_BASELINE = ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py"
DEFAULT_PANEL_ROOTS = [ROOT / "ROUND_1", ROOT / "ROUND_2"]
PANEL_VERSION = "motif_activation_panel_v2"
PRODUCTS = [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM]
PRODUCT_BY_FAMILY = {
    "pepper": [INTARIAN_PEPPER_ROOT],
    "osmium": [ASH_COATED_OSMIUM],
    "mixed": [INTARIAN_PEPPER_ROOT, ASH_COATED_OSMIUM],
}
FIELD_SCALES = {
    "fair_value": 0.25,
    "alpha": 0.15,
    "target_position": 1.0,
    "buy_threshold": 0.15,
    "sell_threshold": 0.15,
    "clear_buy_threshold": 0.15,
    "clear_sell_threshold": 0.15,
    "bid_edge": 0.10,
    "ask_edge": 0.10,
    "passive_size": 1.0,
    "take_size": 1.0,
    "inventory_aversion": 0.10,
    "buy_toxicity": 0.10,
    "sell_toxicity": 0.10,
    "quote_bias": 0.10,
}
FIELD_WEIGHTS = {
    "fair_value": 1.0,
    "alpha": 2.0,
    "target_position": 2.0,
    "buy_threshold": 0.75,
    "sell_threshold": 0.75,
    "clear_buy_threshold": 0.50,
    "clear_sell_threshold": 0.50,
    "bid_edge": 0.75,
    "ask_edge": 0.75,
    "passive_size": 0.75,
    "take_size": 0.75,
    "inventory_aversion": 0.50,
    "buy_toxicity": 0.50,
    "sell_toxicity": 0.50,
    "quote_bias": 1.0,
}
ACTIVATION_THRESHOLD = 2.0
NEUTRAL_CONTAINMENT_THRESHOLD = 3.5
CROSS_PRODUCT_THRESHOLD = 1.0


def run_motif_activation_panel(
    candidate_specs: List[CandidateSpec],
    output_path: Optional[Path] = None,
    report_path: Path = DEFAULT_SIGNAL_REPORT,
    baseline_path: Path = DEFAULT_BASELINE,
    panel_roots: Optional[List[Path]] = None,
    states_per_lane: int = 4,
    samples_per_state: int = 2,
    parent_labels_by_candidate: Optional[Dict[str, List[str]]] = None,
) -> Dict[str, Any]:
    roots = panel_roots or list(DEFAULT_PANEL_ROOTS)
    baseline_cls = load_trader_class(baseline_path, "motif_panel_baseline")
    baseline = baseline_cls()
    panel_definition = _panel_definition(report_path, states_per_lane)
    fixtures = _collect_state_fixtures(
        baseline,
        panel_definition,
        roots=roots,
        samples_per_state=samples_per_state,
    )
    registry = load_candidate_registry()
    parent_labels_by_candidate = parent_labels_by_candidate or {}
    parent_specs: Dict[str, CandidateSpec] = {}
    for spec in candidate_specs:
        parent_labels = list(parent_labels_by_candidate.get(spec.label) or _parent_labels_for_spec(spec))
        for label in parent_labels:
            parent_spec = registry.get(label)
            if parent_spec is not None:
                parent_specs[label] = parent_spec

    candidates: Dict[str, Dict[str, Any]] = {}
    decision_counts: Dict[str, int] = {}
    panel_status_counts: Dict[str, int] = {}
    parent_results: Dict[str, Dict[str, Any]] = {}
    parent_errors: Dict[str, str] = {}
    gate_blocked_count = 0
    degraded_candidate_count = 0
    for index, spec in enumerate(parent_specs.values()):
        module_name = f"motif_panel_parent_{index}_{spec.label}"
        try:
            candidate_cls = load_trader_class(Path(spec.path), module_name)
            candidate = candidate_cls()
            parent_results[spec.label] = _evaluate_candidate(spec, baseline, candidate, panel_definition, fixtures, [])
        except Exception as exc:
            parent_errors[spec.label] = str(exc)
    for index, spec in enumerate(candidate_specs):
        module_name = f"motif_panel_candidate_{index}_{spec.label}"
        parent_labels = list(parent_labels_by_candidate.get(spec.label) or _parent_labels_for_spec(spec))
        try:
            candidate_cls = load_trader_class(Path(spec.path), module_name)
            candidate = candidate_cls()
            result = _evaluate_candidate(spec, baseline, candidate, panel_definition, fixtures, parent_labels)
        except Exception as exc:
            result = _panel_error_result(spec, parent_labels, str(exc))
        if parent_labels and not result.get("degraded", False):
            result["comparison_to_parents"] = _comparison_to_parents(result, parent_labels, parent_results)
        candidates[spec.label] = result
        decision = str(result.get("decision", "review"))
        panel_status = str(result.get("panel_status", "unknown"))
        decision_counts[decision] = decision_counts.get(decision, 0) + 1
        panel_status_counts[panel_status] = panel_status_counts.get(panel_status, 0) + 1
        gate_blocked_count += int(bool(result.get("gate_blocked")))
        degraded_candidate_count += int(bool(result.get("degraded")))

    artifact = {
        "panel_version": PANEL_VERSION,
        "report_path": str(report_path),
        "report_fingerprint": _sha256_file(report_path) if report_path.exists() else None,
        "baseline_path": str(baseline_path),
        "panel_roots": [str(root) for root in roots],
        "states_per_lane": states_per_lane,
        "samples_per_state": samples_per_state,
        "panel_definition": panel_definition,
        "fixture_summary": _fixture_summary(fixtures),
        "candidate_count": len(candidate_specs),
        "decision_counts": decision_counts,
        "panel_status_counts": panel_status_counts,
        "panel_status": "degraded" if degraded_candidate_count else ("partial" if parent_errors else "ok"),
        "gate_blocked_count": gate_blocked_count,
        "degraded_candidate_count": degraded_candidate_count,
        "parent_results": parent_results,
        "parent_errors": parent_errors,
        "candidates": candidates,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(artifact, indent=2, sort_keys=True))
    return artifact


def _panel_definition(report_path: Path, states_per_lane: int) -> Dict[str, Dict[str, List[str]]]:
    report = json.loads(report_path.read_text())
    consistency = report.get("consistency", {})
    per_product: Dict[str, List[tuple[str, float]]] = {product: [] for product in PRODUCTS}
    for state_key, row in consistency.items():
        product, _, state_name = state_key.partition("|")
        if product not in per_product or not row.get("consistent_direction"):
            continue
        per_product[product].append((state_name, abs(float(row.get("overall_m3", 0.0)))))

    definition: Dict[str, Dict[str, List[str]]] = {}
    for product in PRODUCTS:
        ranked = sorted(per_product[product], key=lambda item: (item[1], item[0]), reverse=True)
        activation = [state for state, _ in ranked[:states_per_lane]]
        neutral = [
            state
            for state, _ in sorted(per_product[product], key=lambda item: (item[1], item[0]))
            if state not in activation
        ][:states_per_lane]
        definition[product] = {
            "activation_states": activation,
            "neutral_states": neutral,
        }
    return definition


def _collect_state_fixtures(
    baseline: Any,
    panel_definition: Dict[str, Dict[str, List[str]]],
    roots: List[Path],
    samples_per_state: int,
) -> Dict[str, List[Dict[str, Any]]]:
    wanted = {
        f"{product}|{state}"
        for product, lanes in panel_definition.items()
        for state in lanes.get("activation_states", []) + lanes.get("neutral_states", [])
    }
    fixtures: Dict[str, List[Dict[str, Any]]] = {state_key: [] for state_key in wanted}
    if not wanted:
        return fixtures

    for root in roots:
        timeline = build_timeline(root, 0.0, 0, path_profile="iid")
        trader_state: Dict[str, float] = {}
        for entry in timeline:
            for product in PRODUCTS:
                order_depth = entry["order_depths"].get(product)
                if order_depth is None:
                    continue
                snapshot = baseline.build_snapshot(product, order_depth)
                if snapshot is None:
                    continue
                trader_state = baseline.update_online_state(
                    product,
                    snapshot,
                    entry["market_trades"].get(product, []),
                    [],
                    trader_state,
                )
                for state_name, _ in candidate_states(snapshot, baseline):
                    state_key = f"{product}|{state_name}"
                    if state_key not in wanted or len(fixtures[state_key]) >= samples_per_state:
                        continue
                    fixtures[state_key].append(
                        {
                            "timestamp": int(entry["timestamp"]),
                            "product": product,
                            "path_profile": entry.get("path_profile"),
                            "round_root": root.name,
                            "snapshot": asdict(snapshot),
                            "trader_state": deepcopy(trader_state),
                        }
                    )
            if all(len(items) >= samples_per_state for items in fixtures.values()):
                return fixtures
    return fixtures


def _fixture_summary(fixtures: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    state_counts = {state_key: len(samples) for state_key, samples in sorted(fixtures.items())}
    covered_states = sum(1 for count in state_counts.values() if count > 0)
    return {
        "states": state_counts,
        "missing_states": [state_key for state_key, samples in sorted(fixtures.items()) if not samples],
        "requested_state_count": len(state_counts),
        "covered_state_count": covered_states,
        "coverage_rate": (covered_states / len(state_counts)) if state_counts else 0.0,
    }


def _evaluate_candidate(
    spec: CandidateSpec,
    baseline: Any,
    candidate: Any,
    panel_definition: Dict[str, Dict[str, List[str]]],
    fixtures: Dict[str, List[Dict[str, Any]]],
    parent_labels: List[str],
) -> Dict[str, Any]:
    target_products = PRODUCT_BY_FAMILY.get(spec.product_family, list(PRODUCTS))
    cross_products = [product for product in PRODUCTS if product not in target_products]
    if spec.product_family == "mixed":
        cross_products = list(PRODUCTS)
    target_activation = {
        product: _summarize_lane(
            baseline,
            candidate,
            product,
            panel_definition[product]["activation_states"],
            fixtures,
            ACTIVATION_THRESHOLD,
        )
        for product in target_products
    }
    neutral_containment = {
        product: _summarize_lane(
            baseline,
            candidate,
            product,
            panel_definition[product]["neutral_states"],
            fixtures,
            NEUTRAL_CONTAINMENT_THRESHOLD,
            breach_mode=True,
        )
        for product in target_products
    }
    cross_product_containment = {
        product: _summarize_lane(
            baseline,
            candidate,
            product,
            panel_definition[product]["activation_states"],
            fixtures,
            CROSS_PRODUCT_THRESHOLD,
            breach_mode=True,
        )
        for product in cross_products
    }

    fail_reasons: List[str] = []
    degradation_reasons: List[str] = []
    if any(summary["sample_count"] == 0 for summary in target_activation.values()):
        fail_reasons.append("panel_low_support")
        degradation_reasons.append("panel_low_support")

    for summary in target_activation.values():
        if summary["hit_count"] == 0:
            fail_reasons.append("panel_no_target_activation")
        elif summary["mean_effect_score"] < 1.0:
            fail_reasons.append("panel_weak_target_activation")

    for summary in neutral_containment.values():
        if summary["breach_rate"] >= 0.50:
            fail_reasons.append("panel_neutral_leak")

    for summary in cross_product_containment.values():
        if summary["breach_rate"] > 0.0:
            fail_reasons.append("panel_cross_product_leak")

    fail_reasons = _dedupe(fail_reasons)
    degradation_reasons = _dedupe(degradation_reasons)
    if degradation_reasons:
        decision = "reject"
        eligible_for_replay = False
        panel_status = "degraded"
    elif "panel_no_target_activation" in fail_reasons or "panel_cross_product_leak" in fail_reasons:
        decision = "reject"
        eligible_for_replay = False
        panel_status = "ok"
    elif fail_reasons:
        decision = "review"
        eligible_for_replay = True
        panel_status = "ok"
    else:
        decision = "pass"
        eligible_for_replay = True
        panel_status = "ok"

    activation_rate = _safe_mean([summary["hit_rate"] for summary in target_activation.values()])
    containment_rate = _safe_mean([1.0 - summary["breach_rate"] for summary in neutral_containment.values()])
    cross_product_containment_rate = _safe_mean(
        [1.0 - summary["breach_rate"] for summary in cross_product_containment.values()]
    )
    return {
        "label": spec.label,
        "kind": spec.kind,
        "product_family": spec.product_family,
        "panel_scope": _panel_scope(spec),
        "parent_labels": parent_labels,
        "panel_status": panel_status,
        "degraded": bool(degradation_reasons),
        "degradation_reasons": degradation_reasons,
        "gate_blocked": decision == "reject",
        "decision": decision,
        "eligible_for_replay": eligible_for_replay,
        "fail_reasons": fail_reasons,
        "activation_rate": activation_rate,
        "containment_rate": containment_rate,
        "cross_product_containment_rate": cross_product_containment_rate,
        "target_activation": target_activation,
        "neutral_containment": neutral_containment,
        "cross_product_containment": cross_product_containment,
    }


def _panel_scope(spec: CandidateSpec) -> str:
    if spec.kind in {"structural_blend", "structural_isolate", "structural_ablation"}:
        return "structural_attribution_panel"
    return "motif_activation_panel"


def _parent_labels_for_spec(spec: CandidateSpec) -> List[str]:
    metadata = candidate_metadata_for_path(Path(spec.path))
    return [str(item) for item in metadata.get("parent_labels", []) if item]


def _panel_error_result(spec: CandidateSpec, parent_labels: List[str], error: str) -> Dict[str, Any]:
    return {
        "label": spec.label,
        "kind": spec.kind,
        "product_family": spec.product_family,
        "panel_scope": _panel_scope(spec),
        "parent_labels": parent_labels,
        "panel_status": "degraded",
        "degraded": True,
        "degradation_reasons": ["panel_runtime_error"],
        "gate_blocked": True,
        "decision": "reject",
        "eligible_for_replay": False,
        "fail_reasons": ["panel_runtime_error"],
        "error": error,
        "activation_rate": 0.0,
        "containment_rate": 0.0,
        "cross_product_containment_rate": 0.0,
        "target_activation": {},
        "neutral_containment": {},
        "cross_product_containment": {},
    }


def _mark_result_degraded(result: Dict[str, Any], reason: str) -> None:
    fail_reasons = list(result.get("fail_reasons", []))
    fail_reasons.append(reason)
    degradation_reasons = list(result.get("degradation_reasons", []))
    degradation_reasons.append(reason)
    result["fail_reasons"] = _dedupe(fail_reasons)
    result["degradation_reasons"] = _dedupe(degradation_reasons)
    result["panel_status"] = "degraded"
    result["degraded"] = True
    result["gate_blocked"] = True
    result["decision"] = "reject"
    result["eligible_for_replay"] = False


def _comparison_to_parents(
    result: Dict[str, Any],
    parent_labels: List[str],
    parent_results: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    comparable = [
        parent_results[label]
        for label in parent_labels
        if label in parent_results and not parent_results[label].get("degraded", False)
    ]
    missing_parent_labels = [
        label
        for label in parent_labels
        if label not in parent_results or parent_results[label].get("degraded", False)
    ]
    if not comparable:
        _mark_result_degraded(result, "panel_parent_comparison_unavailable")
        return {
            "parent_labels": parent_labels,
            "available_parent_count": 0,
            "missing_parent_labels": missing_parent_labels,
        }
    best_activation = max(float(item.get("activation_rate") or 0.0) for item in comparable)
    best_containment = max(float(item.get("containment_rate") or 0.0) for item in comparable)
    best_cross = max(float(item.get("cross_product_containment_rate") or 0.0) for item in comparable)
    activation_delta = float(result.get("activation_rate") or 0.0) - best_activation
    containment_delta = float(result.get("containment_rate") or 0.0) - best_containment
    cross_delta = float(result.get("cross_product_containment_rate") or 0.0) - best_cross
    comparison = {
        "parent_labels": parent_labels,
        "available_parent_count": len(comparable),
        "missing_parent_labels": missing_parent_labels,
        "best_parent_activation_rate": best_activation,
        "best_parent_containment_rate": best_containment,
        "best_parent_cross_product_containment_rate": best_cross,
        "activation_delta_vs_best_parent": activation_delta,
        "containment_delta_vs_best_parent": containment_delta,
        "cross_product_containment_delta_vs_best_parent": cross_delta,
    }
    fail_reasons = list(result.get("fail_reasons", []))
    if activation_delta < -0.15:
        fail_reasons.append("panel_parent_activation_regression")
    if containment_delta < -0.10 or cross_delta < -0.10:
        fail_reasons.append("panel_parent_containment_regression")
    fail_reasons = _dedupe(fail_reasons)
    result["fail_reasons"] = fail_reasons
    if "panel_parent_containment_regression" in fail_reasons:
        result["decision"] = "reject"
        result["eligible_for_replay"] = False
        result["gate_blocked"] = True
    elif "panel_parent_activation_regression" in fail_reasons and result.get("decision") == "pass":
        result["decision"] = "review"
        result["gate_blocked"] = False
    return comparison


def _summarize_lane(
    baseline: Any,
    candidate: Any,
    product: str,
    state_names: List[str],
    fixtures: Dict[str, List[Dict[str, Any]]],
    threshold: float,
    breach_mode: bool = False,
) -> Dict[str, Any]:
    state_summaries: Dict[str, Dict[str, Any]] = {}
    total_effects: List[float] = []
    total_hits = 0
    total_samples = 0
    for state_name in state_names:
        state_key = f"{product}|{state_name}"
        samples = fixtures.get(state_key, [])
        effects: List[float] = []
        changed_fields: List[str] = []
        for sample in samples:
            diff = _candidate_diff_for_sample(baseline, candidate, sample)
            effects.append(diff["effect_score"])
            changed_fields.extend(diff["changed_fields"])
        hit_count = sum(effect >= threshold for effect in effects)
        total_effects.extend(effects)
        total_hits += hit_count
        total_samples += len(samples)
        state_summaries[state_key] = {
            "sample_count": len(samples),
            "mean_effect_score": _safe_mean(effects),
            "max_effect_score": max(effects) if effects else 0.0,
            "hit_count": hit_count,
            "changed_fields": _dedupe(changed_fields)[:8],
        }
    hit_rate = (total_hits / total_samples) if total_samples else 0.0
    summary = {
        "state_summaries": state_summaries,
        "sample_count": total_samples,
        "mean_effect_score": _safe_mean(total_effects),
        "max_effect_score": max(total_effects) if total_effects else 0.0,
        "hit_count": total_hits,
        "hit_rate": hit_rate,
    }
    if breach_mode:
        summary["breach_rate"] = hit_rate
    else:
        summary["breach_rate"] = 0.0
    return summary


def _candidate_diff_for_sample(baseline: Any, candidate: Any, sample: Dict[str, Any]) -> Dict[str, Any]:
    snapshot = MarketSnapshot(**sample["snapshot"])
    trader_state = deepcopy(sample["trader_state"])
    baseline_output = _model_output_for_product(
        baseline,
        sample["product"],
        int(sample["timestamp"]),
        snapshot,
        trader_state,
    )
    candidate_output = _model_output_for_product(
        candidate,
        sample["product"],
        int(sample["timestamp"]),
        snapshot,
        deepcopy(trader_state),
    )
    return _model_output_delta(baseline_output, candidate_output)


def _model_output_for_product(
    trader: Any,
    product: str,
    timestamp: int,
    snapshot: MarketSnapshot,
    trader_state: Dict[str, float],
) -> ModelOutput:
    if product == INTARIAN_PEPPER_ROOT:
        return trader.model_pepper_root(timestamp, snapshot, 0, trader_state)
    return trader.model_osmium(timestamp, snapshot, 0, trader_state)


def _model_output_delta(baseline_output: ModelOutput, candidate_output: ModelOutput) -> Dict[str, Any]:
    effect_score = 0.0
    changed_fields: List[str] = []
    field_deltas: Dict[str, float] = {}
    for field_name, scale in FIELD_SCALES.items():
        delta = abs(float(getattr(candidate_output, field_name)) - float(getattr(baseline_output, field_name)))
        field_deltas[field_name] = delta
        if delta >= scale:
            changed_fields.append(field_name)
        effect_score += FIELD_WEIGHTS[field_name] * min(delta / scale, 3.0)
    return {
        "effect_score": effect_score,
        "changed_fields": changed_fields,
        "field_deltas": field_deltas,
    }


def _safe_mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def _dedupe(values: List[str]) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
