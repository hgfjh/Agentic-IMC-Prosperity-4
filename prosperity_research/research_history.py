from __future__ import annotations

import ast
import hashlib
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .candidate_registry import CandidateSpec, candidate_metadata_for_path
from .session_store import SessionState


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class LocalSearchControls:
    radius: int = 2
    descendant_bias: float = 0.0
    radius_shape: str = "flat"
    exclude_negative_neighbors: bool = False


@dataclass(frozen=True)
class LocalSearchNeighbor:
    label: str
    tier: int
    score: float
    base_score: float
    history_rank_score: float
    radius_penalty: float
    descendant_depth: Optional[int]
    descendant_boost: float
    relation_tags: Tuple[str, ...]
    negative_reasons: Tuple[str, ...]
    excluded: bool = False
    exclusion_reason: Optional[str] = None


class ResearchHistoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> Dict[str, Any]:
        if not self.path.exists():
            return self._empty()
        try:
            data = json.loads(self.path.read_text())
        except json.JSONDecodeError:
            return self._empty()
        data.setdefault("schema_version", 3)
        data.setdefault("updated_at", _utc_now_iso())
        data.setdefault("applied_markers", [])
        data.setdefault("candidates", {})
        data.setdefault("families", {})
        data.setdefault("clone_clusters", {})
        data.setdefault("manual_quarantines", {"families": {}, "labels": {}})
        data.setdefault("official_run_index", {})
        data.setdefault("local_search_telemetry", [])
        return data

    def save(self, data: Dict[str, Any]) -> None:
        data["updated_at"] = _utc_now_iso()
        temp_path = self.path.with_suffix(".tmp")
        serialized = json.dumps(data, indent=2, sort_keys=True)
        last_error: Optional[OSError] = None
        for attempt in range(6):
            try:
                temp_path.write_text(serialized)
                temp_path.replace(self.path)
                return
            except OSError as exc:
                last_error = exc
                time.sleep(0.025 * (attempt + 1))
        if last_error is not None:
            raise last_error

    def refresh_candidate_identities(
        self,
        candidate_specs: Dict[str, CandidateSpec],
        *,
        source_filter: Optional[str] = None,
    ) -> Dict[str, Any]:
        data = self.load()
        candidates = data.get("candidates", {})
        updated_labels: List[str] = []
        skipped_missing = 0
        for label, candidate in list(candidates.items()):
            spec = candidate_specs.get(str(label))
            if spec is None:
                skipped_missing += 1
                continue
            if source_filter and spec.source != source_filter:
                continue
            identity = _candidate_identity(
                str(label),
                spec.kind,
                spec.product_family,
                spec.path,
                spec.source,
                candidate_metadata_for_path(Path(spec.path)),
            )
            changed = False
            for key in ("candidate_fingerprint", "semantic_fingerprint", "clone_cluster_id", "lineage_key", "recipe", "parent_labels"):
                value = identity.get(key)
                if value and candidate.get(key) != value:
                    candidate[key] = value
                    changed = True
            candidate["kind"] = spec.kind
            candidate["product_family"] = spec.product_family
            candidate["path"] = spec.path
            candidate["source"] = spec.source
            if changed:
                updated_labels.append(str(label))
                cluster_id = str(identity.get("clone_cluster_id") or "")
                if cluster_id:
                    cluster = data.setdefault("clone_clusters", {}).setdefault(
                        cluster_id,
                        {
                            "clone_cluster_id": cluster_id,
                            "semantic_fingerprint": identity.get("semantic_fingerprint"),
                            "recipe": identity.get("recipe"),
                            "product_family": spec.product_family,
                            "kind": spec.kind,
                            "labels": [],
                            "seen_count": 0,
                            "local_pass_count": 0,
                            "local_reject_count": 0,
                            "round_portable_count": 0,
                            "round_reject_count": 0,
                            "official_positive_count": 0,
                            "official_negative_count": 0,
                        },
                    )
                    labels = cluster.setdefault("labels", [])
                    if str(label) not in labels:
                        labels.append(str(label))
                        labels.sort()
        if updated_labels:
            self.save(data)
        return {
            "updated_count": len(updated_labels),
            "updated_labels": updated_labels[:50],
            "skipped_missing_registry_count": skipped_missing,
        }

    def ingest_session(
        self,
        session: SessionState,
        candidate_specs: Dict[str, CandidateSpec],
    ) -> Dict[str, Any]:
        data = self.load()
        markers = set(data.get("applied_markers", []))
        idea_snapshot = session.evidence_snapshots.get("idea_library", {})
        round_snapshot = session.evidence_snapshots.get("round_aware", {})
        idea_fresh = _is_fresh_snapshot(idea_snapshot)
        round_fresh = _is_fresh_snapshot(round_snapshot)

        for candidate in session.candidate_frontier:
            spec = candidate_specs.get(candidate.label)
            panel = candidate.metadata.get("motif_activation_panel", {})
            payload = {
                "suite_verdict": candidate.suite_verdict,
                "restore_verdict": candidate.restore_verdict,
                "estimated_edge": candidate.estimated_edge,
                "metadata": candidate.metadata,
                "main_risks": candidate.main_risks,
                "observation_context": {
                    "session_id": session.session_id,
                    "idea_fresh": idea_fresh,
                    "round_fresh": round_fresh,
                    "panel_observed": isinstance(panel, dict) and bool(panel),
                    "panel_degraded": isinstance(panel, dict) and bool(panel.get("degraded")),
                },
            }
            self._ingest_candidate_event(
                data,
                markers,
                marker=f"frontier:{session.session_id}:{candidate.candidate_id}:{_stable_json(payload)}",
                label=candidate.label,
                kind=candidate.kind,
                product_family=candidate.metadata.get("product_family") or (spec.product_family if spec else "mixed"),
                path=candidate.candidate_path,
                source=spec.source if spec is not None else "unknown",
                payload=payload,
            )

        for item in session.rejected_candidates:
            label = str(item.get("label", ""))
            if not label:
                continue
            spec = candidate_specs.get(label)
            payload = {
                "suite_verdict": item.get("suite_verdict"),
                "reasons": item.get("reasons", []),
            }
            self._ingest_candidate_event(
                data,
                markers,
                marker=f"rejected:{session.session_id}:{label}:{_stable_json(payload)}",
                label=label,
                kind=spec.kind if spec is not None else "candidate",
                product_family=spec.product_family if spec is not None else "mixed",
                path=spec.path if spec is not None else None,
                source=spec.source if spec is not None else "unknown",
                payload=payload,
            )

        for batch in session.generated_batches:
            batch_id = str(batch.get("batch_id", ""))
            for proposal in batch.get("proposals", []):
                label = str(proposal.get("label", ""))
                if not label:
                    continue
                spec = candidate_specs.get(label)
                payload = {
                    "metadata": {
                        "motif_activation_panel": proposal.get("motif_activation_panel"),
                        "clone_cluster_id": proposal.get("clone_cluster_id"),
                        "semantic_fingerprint": proposal.get("semantic_fingerprint"),
                        "recipe": proposal.get("recipe"),
                        "parent_labels": proposal.get("parent_labels", []),
                        "lineage_key": proposal.get("lineage_key"),
                        "trust_vetoes": proposal.get("trust_vetoes", []),
                        "selection_reasons": proposal.get("selection_reasons", []),
                    },
                    "estimated_edge": proposal.get("score"),
                    "reasons": proposal.get("reasons", []),
                }
                self._ingest_candidate_event(
                    data,
                    markers,
                    marker=f"proposal:{session.session_id}:{batch_id}:{label}:{_stable_json(payload)}",
                    label=label,
                    kind=str(proposal.get("kind") or (spec.kind if spec is not None else "candidate")),
                    product_family=str(
                        proposal.get("product_family") or (spec.product_family if spec is not None else "mixed")
                    ),
                    path=str(proposal.get("path") or (spec.path if spec is not None else "")) or None,
                    source=spec.source if spec is not None else "unknown",
                    payload=payload,
                )

        official_records = session.evidence_snapshots.get("official_records", {})
        for label, record in official_records.items():
            spec = candidate_specs.get(label)
            marker = f"official:{label}:{','.join(sorted(str(item) for item in record.get('run_ids', [])))}"
            self._ingest_candidate_event(
                data,
                markers,
                marker=marker,
                label=label,
                kind=spec.kind if spec is not None else "candidate",
                product_family=spec.product_family if spec is not None else "mixed",
                path=spec.path if spec is not None else None,
                source=spec.source if spec is not None else "unknown",
                payload={"official": record},
            )
            for run_id in record.get("run_ids", []):
                data["official_run_index"][str(run_id)] = {
                    "candidate_label": label,
                    "session_id": session.session_id,
                    "record": record,
                }

        self.save(data)
        return data

    def candidate_summary(self, label: str) -> Dict[str, Any]:
        data = self.load()
        return dict(data.get("candidates", {}).get(label, {}))

    def family_summary(self, kind: str, product_family: str) -> Dict[str, Any]:
        data = self.load()
        family_key = _family_key(kind, product_family)
        return dict(data.get("families", {}).get(family_key, {}))

    def clone_cluster_summary(self, cluster_id: Optional[str]) -> Dict[str, Any]:
        if not cluster_id:
            return {}
        data = self.load()
        return dict(data.get("clone_clusters", {}).get(cluster_id, {}))

    def official_record_for_candidate(self, label: str) -> Optional[Dict[str, Any]]:
        history = self.candidate_summary(label)
        record = history.get("latest_official_record")
        return dict(record) if isinstance(record, dict) else None

    def official_record_for_run_id(self, run_id: str) -> Optional[Dict[str, Any]]:
        data = self.load()
        item = data.get("official_run_index", {}).get(str(run_id))
        if not isinstance(item, dict):
            return None
        record = item.get("record")
        return dict(record) if isinstance(record, dict) else None

    def semantic_neighbor_labels(
        self,
        anchor_label: str,
        candidate_specs: Dict[str, CandidateSpec],
        limit: int = 6,
        radius: int = 2,
    ) -> List[str]:
        search = self.semantic_neighbor_search(
            anchor_label,
            candidate_specs,
            limit=limit,
            controls=LocalSearchControls(radius=max(1, radius)),
        )
        return [str(item.get("label", "")) for item in search.get("selected", []) if item.get("label")]

    def semantic_neighbor_search(
        self,
        anchor_label: str,
        candidate_specs: Dict[str, CandidateSpec],
        limit: int = 6,
        controls: Optional[LocalSearchControls] = None,
    ) -> Dict[str, Any]:
        data = self.load()
        anchor_spec = candidate_specs.get(anchor_label)
        if anchor_spec is None:
            return {
                "anchor_label": anchor_label,
                "controls": asdict(controls or LocalSearchControls()),
                "selected": [],
                "excluded": [],
            }
        controls = controls or LocalSearchControls()
        normalized_controls = LocalSearchControls(
            radius=max(1, int(controls.radius)),
            descendant_bias=float(controls.descendant_bias),
            radius_shape=_normalize_radius_shape(controls.radius_shape),
            exclude_negative_neighbors=bool(controls.exclude_negative_neighbors),
        )
        anchor_history = data.get("candidates", {}).get(anchor_label, {})
        metadata_cache = {label: _candidate_metadata_snapshot(spec) for label, spec in candidate_specs.items()}
        anchor_meta = metadata_cache.get(anchor_label, {})
        anchor_cluster = str(anchor_history.get("clone_cluster_id") or anchor_meta.get("clone_cluster_id") or "")
        anchor_fp = str(anchor_history.get("semantic_fingerprint") or anchor_meta.get("semantic_fingerprint") or "")
        anchor_lineage = str(anchor_history.get("lineage_key") or anchor_meta.get("lineage_key") or "")
        anchor_recipe = str(anchor_history.get("recipe") or anchor_meta.get("recipe") or anchor_spec.kind)
        anchor_parents = {str(item) for item in anchor_meta.get("parent_labels", []) if item}
        descendant_depths = _descendant_depths(anchor_label, metadata_cache)
        ranked: List[LocalSearchNeighbor] = []
        excluded: List[LocalSearchNeighbor] = []
        for label, spec in candidate_specs.items():
            if label == anchor_label:
                continue
            history = data.get("candidates", {}).get(label, {})
            meta = metadata_cache.get(label, {})
            tier = 4
            history_score = max(0.0, _candidate_rank_score(history))
            score = history_score
            relation_tags: List[str] = []
            cluster_id = str(history.get("clone_cluster_id") or meta.get("clone_cluster_id") or "")
            semantic_fp = str(history.get("semantic_fingerprint") or meta.get("semantic_fingerprint") or "")
            lineage_key = str(history.get("lineage_key") or meta.get("lineage_key") or "")
            recipe = str(history.get("recipe") or meta.get("recipe") or spec.kind)
            parent_labels = {str(item) for item in meta.get("parent_labels", []) if item}
            shared_parents = len(anchor_parents & parent_labels)
            descendant_depth = descendant_depths.get(label)
            if anchor_cluster and cluster_id and anchor_cluster == cluster_id:
                tier = 1
                score += 120.0
                relation_tags.append("clone_cluster")
            elif anchor_fp and semantic_fp and anchor_fp == semantic_fp:
                tier = 1
                score += 110.0
                relation_tags.append("semantic_fingerprint")
            if descendant_depth is not None:
                tier = min(tier, max(1, int(descendant_depth)))
                relation_tags.append("descendant")
            elif anchor_lineage and lineage_key and anchor_lineage == lineage_key:
                tier = 2
                score += 70.0
                relation_tags.append("lineage")
            elif shared_parents > 0:
                tier = 2
                score += 24.0 * shared_parents
                relation_tags.append("shared_parent")
            elif recipe == anchor_recipe:
                tier = 2
                score += 18.0
                relation_tags.append("recipe")
            if spec.product_family == anchor_spec.product_family:
                tier = min(tier, 3)
                score += 12.0
                relation_tags.append("same_family")
            if spec.kind == anchor_spec.kind:
                tier = min(tier, 3)
                score += 6.0
                relation_tags.append("same_kind")
            if tier > max(1, normalized_controls.radius):
                continue
            base_score = score
            descendant_boost = 0.0
            if descendant_depth is not None and normalized_controls.descendant_bias > 0.0:
                descendant_boost = normalized_controls.descendant_bias / max(1, int(descendant_depth))
                score += descendant_boost
            radius_penalty = _radius_penalty(tier, normalized_controls.radius_shape)
            score -= radius_penalty
            negative_profile = _negative_neighbor_profile(history)
            neighbor = LocalSearchNeighbor(
                label=label,
                tier=tier,
                score=round(score, 4),
                base_score=round(base_score, 4),
                history_rank_score=round(_candidate_rank_score(history), 4),
                radius_penalty=round(radius_penalty, 4),
                descendant_depth=descendant_depth,
                descendant_boost=round(descendant_boost, 4),
                relation_tags=tuple(sorted(set(relation_tags))),
                negative_reasons=tuple(negative_profile["reasons"]),
                excluded=False,
                exclusion_reason=None,
            )
            if normalized_controls.exclude_negative_neighbors and negative_profile["is_negative"]:
                excluded.append(
                    LocalSearchNeighbor(
                        **{
                            **asdict(neighbor),
                            "excluded": True,
                            "exclusion_reason": "negative_neighbor",
                        }
                    )
                )
                continue
            ranked.append(neighbor)
        ranked.sort(key=lambda item: (-item.score, item.tier, item.label))
        excluded.sort(key=lambda item: (-item.score, item.tier, item.label))
        return {
            "anchor_label": anchor_label,
            "controls": asdict(normalized_controls),
            "selected": [asdict(item) for item in ranked[: max(1, limit)]],
            "excluded": [asdict(item) for item in excluded],
        }

    def local_search_negative_profile(self, label: str) -> Dict[str, Any]:
        history = self.candidate_summary(label)
        return _negative_neighbor_profile(history)

    def recommend_local_search_controls(
        self,
        anchor_label: str,
        candidate_specs: Dict[str, CandidateSpec],
        mode: str = "auto",
    ) -> Dict[str, Any]:
        data = self.load()
        anchor_spec = candidate_specs.get(anchor_label)
        if anchor_spec is None:
            controls = LocalSearchControls()
            return {
                "anchor_label": anchor_label,
                "controls": asdict(controls),
                "confidence": "low",
                "auto_apply": False,
                "rationale": ["anchor_missing"],
                "evidence": {},
            }
        metadata_cache = {label: _candidate_metadata_snapshot(spec) for label, spec in candidate_specs.items()}
        anchor_history = data.get("candidates", {}).get(anchor_label, {})
        anchor_meta = metadata_cache.get(anchor_label, {})
        anchor_cluster = str(anchor_history.get("clone_cluster_id") or anchor_meta.get("clone_cluster_id") or "")
        anchor_fp = str(anchor_history.get("semantic_fingerprint") or anchor_meta.get("semantic_fingerprint") or "")
        anchor_lineage = str(anchor_history.get("lineage_key") or anchor_meta.get("lineage_key") or "")
        anchor_recipe = str(anchor_history.get("recipe") or anchor_meta.get("recipe") or anchor_spec.kind)
        anchor_parents = {str(item) for item in anchor_meta.get("parent_labels", []) if item}
        family_preset = self._best_adaptive_preset(
            data,
            product_family=anchor_spec.product_family,
            anchor_recipe=anchor_recipe,
            mode=mode,
        )
        descendant_depths = _descendant_depths(anchor_label, metadata_cache)
        tier_stats: Dict[int, Dict[str, int]] = {
            1: {"positive": 0, "negative": 0},
            2: {"positive": 0, "negative": 0},
            3: {"positive": 0, "negative": 0},
        }
        descendant_positive = 0
        descendant_negative = 0
        same_cluster_positive = 0
        same_lineage_positive = 0
        same_recipe_positive = 0
        nearby_positive = 0
        nearby_negative = 0
        for label, spec in candidate_specs.items():
            if label == anchor_label:
                continue
            history = data.get("candidates", {}).get(label, {})
            if not history:
                continue
            meta = metadata_cache.get(label, {})
            cluster_id = str(history.get("clone_cluster_id") or meta.get("clone_cluster_id") or "")
            semantic_fp = str(history.get("semantic_fingerprint") or meta.get("semantic_fingerprint") or "")
            lineage_key = str(history.get("lineage_key") or meta.get("lineage_key") or "")
            recipe = str(history.get("recipe") or meta.get("recipe") or spec.kind)
            parent_labels = {str(item) for item in meta.get("parent_labels", []) if item}
            shared_parents = len(anchor_parents & parent_labels)
            descendant_depth = descendant_depths.get(label)
            tier = 4
            if anchor_cluster and cluster_id and anchor_cluster == cluster_id:
                tier = 1
            elif anchor_fp and semantic_fp and anchor_fp == semantic_fp:
                tier = 1
            elif descendant_depth is not None:
                tier = min(3, max(1, int(descendant_depth)))
            elif anchor_lineage and lineage_key and anchor_lineage == lineage_key:
                tier = 2
            elif shared_parents > 0:
                tier = 2
            elif recipe == anchor_recipe:
                tier = 2
            elif spec.product_family == anchor_spec.product_family:
                tier = 3
            elif spec.kind == anchor_spec.kind:
                tier = 3
            if tier > 3:
                continue
            positive_profile = _positive_neighbor_profile(history)
            negative_profile = _negative_neighbor_profile(history)
            if positive_profile["is_positive"]:
                tier_stats[tier]["positive"] += 1
                if tier <= 2:
                    nearby_positive += 1
                if descendant_depth is not None:
                    descendant_positive += 1
                if anchor_cluster and cluster_id and anchor_cluster == cluster_id:
                    same_cluster_positive += 1
                if anchor_lineage and lineage_key and anchor_lineage == lineage_key:
                    same_lineage_positive += 1
                if recipe == anchor_recipe:
                    same_recipe_positive += 1
            if negative_profile["is_negative"]:
                tier_stats[tier]["negative"] += 1
                if tier <= 2:
                    nearby_negative += 1
                if descendant_depth is not None:
                    descendant_negative += 1
        positive_total = sum(bucket["positive"] for bucket in tier_stats.values())
        negative_total = sum(bucket["negative"] for bucket in tier_stats.values())
        radius = 2
        if tier_stats[3]["positive"] >= 2 and tier_stats[3]["positive"] >= tier_stats[3]["negative"]:
            radius = 3
        elif nearby_positive == 0 and tier_stats[3]["positive"] == 0:
            radius = 1
        radius_shape = "flat"
        if tier_stats[3]["negative"] > tier_stats[3]["positive"] and nearby_positive > 0:
            radius_shape = "steep"
        elif tier_stats[3]["positive"] == 0 and nearby_positive > 0:
            radius_shape = "linear"
        descendant_bias = 0.0
        if descendant_positive > 0 and descendant_positive >= descendant_negative:
            descendant_bias = round(min(3.0, 1.5 + 0.5 * min(descendant_positive, 3)), 2)
        exclude_negative_neighbors = negative_total > 0 and negative_total >= positive_total
        rationale: List[str] = []
        if same_cluster_positive > 0:
            rationale.append("winning_clone_cluster_neighbors")
        if same_lineage_positive > 0:
            rationale.append("winning_lineage_neighbors")
        if same_recipe_positive > 0:
            rationale.append("winning_recipe_neighbors")
        if descendant_positive > 0 and descendant_positive >= descendant_negative:
            rationale.append("descendants_have_positive_history")
        if tier_stats[3]["positive"] >= 2 and tier_stats[3]["positive"] >= tier_stats[3]["negative"]:
            rationale.append("farther_tier_winners_exist")
        if exclude_negative_neighbors:
            rationale.append("negative_neighbors_outnumber_positive_neighbors")
        confidence = "low"
        if positive_total >= 3 and bool(rationale):
            confidence = "high"
        elif positive_total >= 1 and bool(rationale):
            confidence = "medium"
        controls = LocalSearchControls(
            radius=radius,
            descendant_bias=descendant_bias,
            radius_shape=radius_shape,
            exclude_negative_neighbors=exclude_negative_neighbors,
        )
        preset_controls = family_preset.get("controls", {}) if isinstance(family_preset, dict) else {}
        if confidence == "low" and family_preset.get("confidence") in {"medium", "high"}:
            controls = LocalSearchControls(
                radius=max(1, int(preset_controls.get("radius", controls.radius) or controls.radius)),
                descendant_bias=float(preset_controls.get("descendant_bias", controls.descendant_bias) or controls.descendant_bias),
                radius_shape=_normalize_radius_shape(str(preset_controls.get("radius_shape", controls.radius_shape))),
                exclude_negative_neighbors=bool(
                    preset_controls.get("exclude_negative_neighbors", controls.exclude_negative_neighbors)
                ),
            )
            confidence = str(family_preset.get("confidence"))
            rationale.append("telemetry_family_preset")
        elif family_preset.get("confidence") in {"medium", "high"}:
            rationale.append("telemetry_family_preset_available")
        return {
            "anchor_label": anchor_label,
            "controls": asdict(controls),
            "confidence": confidence,
            "auto_apply": confidence in {"medium", "high"},
            "rationale": rationale or ["insufficient_anchor_history"],
            "evidence": {
                "tier_stats": tier_stats,
                "positive_neighbor_count": positive_total,
                "negative_neighbor_count": negative_total,
                "descendant_positive_count": descendant_positive,
                "descendant_negative_count": descendant_negative,
                "same_cluster_positive_count": same_cluster_positive,
                "same_lineage_positive_count": same_lineage_positive,
                "same_recipe_positive_count": same_recipe_positive,
                "telemetry_summary": self._local_search_telemetry_summary(data, anchor_label),
                "family_preset": family_preset,
            },
        }

    def record_local_search_telemetry(
        self,
        *,
        session_id: str,
        anchor_label: str,
        product_family: str,
        anchor_kind: str,
        anchor_recipe: str,
        mode: str,
        recommended: Dict[str, Any],
        resolved_controls: Dict[str, Any],
        parent_labels: List[str],
        local_neighbor_labels: List[str],
        excluded_neighbor_labels: List[str],
        generated_labels: List[str],
        summary: Dict[str, Any],
    ) -> Dict[str, Any]:
        data = self.load()
        events = data.setdefault("local_search_telemetry", [])
        if not isinstance(events, list):
            events = []
            data["local_search_telemetry"] = events
        recommended_controls = recommended.get("controls", {}) if isinstance(recommended, dict) else {}
        event = {
            "event_id": f"local_search_{hashlib.sha1(_stable_json({'session_id': session_id, 'anchor': anchor_label, 'generated': generated_labels, 'created_at': _utc_now_iso()}).encode('utf-8')).hexdigest()[:16]}",
            "session_id": session_id,
            "anchor_label": anchor_label,
            "product_family": product_family,
            "anchor_kind": anchor_kind,
            "anchor_recipe": anchor_recipe,
            "mode": mode,
            "created_at": _utc_now_iso(),
            "recommended_controls": dict(recommended_controls) if isinstance(recommended_controls, dict) else {},
            "resolved_controls": dict(resolved_controls),
            "control_diff": _control_diff(
                recommended_controls if isinstance(recommended_controls, dict) else {},
                resolved_controls,
            ),
            "recommendation_confidence": recommended.get("confidence") if isinstance(recommended, dict) else None,
            "recommendation_rationale": list(recommended.get("rationale", [])) if isinstance(recommended, dict) else [],
            "adaptive_applied": bool(recommended.get("applied")) if isinstance(recommended, dict) else False,
            "parent_labels": list(parent_labels),
            "local_neighbor_labels": list(local_neighbor_labels),
            "excluded_neighbor_labels": list(excluded_neighbor_labels),
            "generated_labels": list(generated_labels),
            "summary": dict(summary),
        }
        events.append(event)
        data["local_search_telemetry"] = events[-500:]
        self.save(data)
        return event

    def local_search_telemetry_summary(self, anchor_label: Optional[str] = None) -> Dict[str, Any]:
        data = self.load()
        return self._local_search_telemetry_summary(data, anchor_label)

    def adaptive_family_presets(self) -> Dict[str, Any]:
        data = self.load()
        keys = sorted(
            {
                (
                    str(event.get("product_family") or ""),
                    str(event.get("anchor_recipe") or event.get("anchor_kind") or ""),
                    str(event.get("mode") or "auto"),
                )
                for event in data.get("local_search_telemetry", [])
                if isinstance(event, dict) and event.get("product_family")
            }
        )
        presets = {
            self._preset_key(product_family, recipe, mode): self._adaptive_preset(
                data,
                product_family=product_family,
                anchor_recipe=recipe,
                mode=mode,
            )
            for product_family, recipe, mode in keys
        }
        return {
            "generated_at": _utc_now_iso(),
            "preset_count": len(presets),
            "presets": presets,
        }

    def _best_adaptive_preset(
        self,
        data: Dict[str, Any],
        *,
        product_family: str,
        anchor_recipe: str,
        mode: str,
    ) -> Dict[str, Any]:
        candidates = [
            self._adaptive_preset(data, product_family=product_family, anchor_recipe=anchor_recipe, mode=mode),
            self._adaptive_preset(data, product_family=product_family, anchor_recipe=anchor_recipe, mode="*"),
            self._adaptive_preset(data, product_family=product_family, anchor_recipe="*", mode=mode),
            self._adaptive_preset(data, product_family=product_family, anchor_recipe="*", mode="*"),
        ]
        confidence_rank = {"high": 3, "medium": 2, "low": 1}
        candidates.sort(
            key=lambda item: (
                confidence_rank.get(str(item.get("confidence") or "low"), 0),
                int(item.get("specificity_score", 0)),
                int(item.get("positive_event_count", 0)),
                -int(item.get("negative_event_count", 0)),
                int(item.get("event_count", 0)),
            ),
            reverse=True,
        )
        return candidates[0]

    def _local_search_telemetry_summary(self, data: Dict[str, Any], anchor_label: Optional[str]) -> Dict[str, Any]:
        candidates = data.get("candidates", {})
        events = data.get("local_search_telemetry", [])
        if not isinstance(events, list):
            events = []
        filtered = [
            event for event in events
            if isinstance(event, dict) and (not anchor_label or event.get("anchor_label") == anchor_label)
        ]
        outcomes = [_local_search_event_outcome(event, candidates) for event in filtered]
        compared = [outcome for outcome in outcomes if outcome.get("generated_count", 0) > 0]
        positive = [outcome for outcome in compared if outcome.get("positive_count", 0) > 0]
        negative = [outcome for outcome in compared if outcome.get("negative_count", 0) > 0]
        applied = [event for event in filtered if event.get("adaptive_applied")]
        overridden = [event for event in filtered if event.get("control_diff")]
        return {
            "anchor_label": anchor_label,
            "event_count": len(filtered),
            "adaptive_applied_count": len(applied),
            "operator_override_count": len(overridden),
            "generated_label_count": sum(int(outcome.get("generated_count", 0)) for outcome in outcomes),
            "positive_outcome_event_count": len(positive),
            "negative_outcome_event_count": len(negative),
            "latest_event": filtered[-1] if filtered else None,
            "latest_outcome": outcomes[-1] if outcomes else None,
            "family_presets": self.adaptive_family_presets().get("presets", {}) if anchor_label is None else {},
        }

    def _adaptive_preset(
        self,
        data: Dict[str, Any],
        *,
        product_family: str,
        anchor_recipe: Optional[str],
        mode: str,
    ) -> Dict[str, Any]:
        candidates = data.get("candidates", {})
        events = data.get("local_search_telemetry", [])
        if not isinstance(events, list):
            events = []
        matching = [
            event for event in events
            if isinstance(event, dict)
            and str(event.get("product_family") or "") == str(product_family)
            and (str(mode or "auto") == "*" or str(event.get("mode") or "auto") == str(mode or "auto"))
            and (
                not anchor_recipe
                or str(anchor_recipe) == "*"
                or str(event.get("anchor_recipe") or event.get("anchor_kind") or "") == str(anchor_recipe)
            )
        ]
        outcomes = [
            (event, _local_search_event_outcome(event, candidates))
            for event in matching
        ]
        positive_events = [
            event for event, outcome in outcomes
            if int(outcome.get("positive_count", 0)) > 0 and int(outcome.get("negative_count", 0)) == 0
        ]
        negative_events = [
            event for event, outcome in outcomes
            if int(outcome.get("negative_count", 0)) > 0 and int(outcome.get("positive_count", 0)) == 0
        ]
        distinct_positive_anchors = {str(event.get("anchor_label") or "") for event in positive_events}
        if not positive_events:
            return {
                "product_family": product_family,
                "anchor_recipe": anchor_recipe,
                "mode": mode,
                "preset_key": self._preset_key(product_family, str(anchor_recipe or "*"), str(mode or "*")),
                "specificity_score": int(str(anchor_recipe or "*") != "*") + int(str(mode or "*") != "*"),
                "confidence": "low",
                "controls": asdict(LocalSearchControls()),
                "event_count": len(matching),
                "positive_event_count": 0,
                "negative_event_count": len(negative_events),
                "rationale": ["no_positive_telemetry_outcomes"],
            }
        radii = [int(event.get("resolved_controls", {}).get("radius", 2) or 2) for event in positive_events]
        biases = [float(event.get("resolved_controls", {}).get("descendant_bias", 0.0) or 0.0) for event in positive_events]
        shapes = [str(event.get("resolved_controls", {}).get("radius_shape", "flat") or "flat") for event in positive_events]
        excludes = [
            bool(event.get("resolved_controls", {}).get("exclude_negative_neighbors", False))
            for event in positive_events
        ]
        controls = LocalSearchControls(
            radius=max(1, _most_common_int(radii, default=2)),
            descendant_bias=round(sum(biases) / max(1, len(biases)), 2),
            radius_shape=_most_common_str(shapes, default="flat"),
            exclude_negative_neighbors=(sum(1 for item in excludes if item) > len(excludes) / 2.0),
        )
        if len(positive_events) >= 3 and len(distinct_positive_anchors) >= 2 and len(positive_events) > len(negative_events):
            confidence = "high"
        elif len(positive_events) >= 2 and len(positive_events) >= len(negative_events):
            confidence = "medium"
        else:
            confidence = "low"
        return {
            "product_family": product_family,
            "anchor_recipe": anchor_recipe,
            "mode": mode,
            "preset_key": self._preset_key(product_family, str(anchor_recipe or "*"), str(mode or "*")),
            "specificity_score": int(str(anchor_recipe or "*") != "*") + int(str(mode or "*") != "*"),
            "confidence": confidence,
            "controls": asdict(controls),
            "event_count": len(matching),
            "positive_event_count": len(positive_events),
            "negative_event_count": len(negative_events),
            "distinct_positive_anchor_count": len(distinct_positive_anchors),
            "rationale": ["positive_generated_children_from_prior_local_search"],
        }

    def _preset_key(self, product_family: str, anchor_recipe: str, mode: str) -> str:
        return f"{product_family}|{anchor_recipe}|{mode or 'auto'}"

    def top_history_labels(self, candidate_specs: Dict[str, CandidateSpec], limit: int = 12) -> list[str]:
        data = self.load()
        scored: list[tuple[float, str]] = []
        for label, spec in candidate_specs.items():
            history = data.get("candidates", {}).get(label, {})
            score = _candidate_rank_score(history)
            if history.get("best_estimated_edge") is not None:
                score += max(0.0, float(history["best_estimated_edge"]))
            scored.append((score, label))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [label for _, label in scored[:limit]]

    def canonical_frontier_labels(
        self,
        candidate_specs: Dict[str, CandidateSpec],
        focus_family: Optional[str] = None,
        limit: int = 8,
    ) -> List[str]:
        data = self.load()
        ranked: List[tuple[float, str]] = []
        seen_clusters: set[str] = set()
        for label, spec in candidate_specs.items():
            history = data.get("candidates", {}).get(label, {})
            if not history:
                continue
            if focus_family and spec.product_family not in {focus_family, "mixed"}:
                continue
            quarantine = self.quarantine_for_candidate(label, spec.kind, spec.product_family)
            if quarantine.get("blocked"):
                continue
            score = _candidate_rank_score(history)
            if history.get("latest_promotion_decision") == "promote":
                score += 20.0
            elif history.get("latest_promotion_decision") == "wait_official":
                score += 12.0
            cluster_id = str(history.get("clone_cluster_id") or "")
            if cluster_id and cluster_id in seen_clusters:
                score -= 8.0
            ranked.append((score, label))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        selected: List[str] = []
        for _, label in ranked:
            history = data.get("candidates", {}).get(label, {})
            cluster_id = str(history.get("clone_cluster_id") or "")
            if cluster_id and cluster_id in seen_clusters:
                continue
            selected.append(label)
            if cluster_id:
                seen_clusters.add(cluster_id)
            if len(selected) >= limit:
                break
        return selected

    def rank_unexplained_outcomes(
        self,
        candidate_specs: Dict[str, CandidateSpec],
        limit: int = 5,
    ) -> Dict[str, List[Dict[str, Any]]]:
        winners: List[Dict[str, Any]] = []
        losers: List[Dict[str, Any]] = []
        data = self.load()
        for label, spec in candidate_specs.items():
            history = data.get("candidates", {}).get(label, {})
            if not history:
                continue
            fresh = _fresh_profile_from_history(history)
            cumulative = _cumulative_profile_from_history(history)
            net_shift = float(fresh["net_score"]) - float(cumulative["net_score"])
            row = {
                "label": label,
                "kind": spec.kind,
                "product_family": spec.product_family,
                "clone_cluster_id": history.get("clone_cluster_id"),
                "semantic_fingerprint": history.get("semantic_fingerprint"),
                "latest_promotion_decision": history.get("latest_promotion_decision"),
                "fresh": fresh,
                "cumulative": cumulative,
                "net_shift": net_shift,
                "why_ranked": _why_ranked_fresh_vs_cumulative(history, fresh, cumulative),
            }
            if float(fresh["net_score"]) > 0.0 and float(cumulative["net_score"]) <= 0.0:
                row["explanation_gap"] = net_shift
                winners.append(row)
            elif float(cumulative["net_score"]) > 0.0 and float(fresh["net_score"]) <= 0.0:
                row["explanation_gap"] = abs(net_shift)
                losers.append(row)
        winners.sort(key=lambda item: (float(item.get("explanation_gap") or 0.0), item["label"]), reverse=True)
        losers.sort(key=lambda item: (float(item.get("explanation_gap") or 0.0), item["label"]), reverse=True)
        return {
            "winners": winners[:limit],
            "losers": losers[:limit],
        }

    def related_labels(
        self,
        anchor_label: str,
        candidate_specs: Dict[str, CandidateSpec],
        focus_family: Optional[str] = None,
        limit: int = 8,
    ) -> List[str]:
        data = self.load()
        anchor = data.get("candidates", {}).get(anchor_label, {})
        if not anchor:
            return []
        anchor_cluster = str(anchor.get("clone_cluster_id") or "")
        anchor_semantic = str(anchor.get("semantic_fingerprint") or "")
        anchor_lineage = str(anchor.get("lineage_key") or "")
        anchor_parents = set(str(item) for item in anchor.get("parent_labels", []) if item)
        scored: List[tuple[float, str]] = []
        for label, spec in candidate_specs.items():
            if label == anchor_label:
                continue
            if focus_family and spec.product_family not in {focus_family, "mixed"}:
                continue
            history = data.get("candidates", {}).get(label, {})
            if not history:
                continue
            score = 0.0
            cluster_id = str(history.get("clone_cluster_id") or "")
            if anchor_cluster and cluster_id == anchor_cluster:
                score += 100.0
            semantic = str(history.get("semantic_fingerprint") or "")
            if anchor_semantic and semantic == anchor_semantic:
                score += 80.0
            lineage = str(history.get("lineage_key") or "")
            if anchor_lineage and lineage == anchor_lineage:
                score += 60.0
            parent_labels = set(str(item) for item in history.get("parent_labels", []) if item)
            if anchor_label in parent_labels or label in anchor_parents:
                score += 40.0
            score += float(len(anchor_parents & parent_labels)) * 8.0
            if history.get("latest_promotion_decision") in {"promote", "wait_official"}:
                score += 15.0
            score += max(0.0, _candidate_rank_score(history))
            if score > 0.0:
                scored.append((score, label))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [label for _, label in scored[:limit]]

    def set_manual_family_quarantine(
        self,
        product_family: str,
        reason: str,
        kind: Optional[str] = None,
        source: str = "manual",
    ) -> Dict[str, Any]:
        data = self.load()
        key = _family_key(kind or "*", product_family)
        families = data.setdefault("manual_quarantines", {}).setdefault("families", {})
        families[key] = {
            "kind": kind or "*",
            "product_family": product_family,
            "reason": reason,
            "source": source,
            "updated_at": _utc_now_iso(),
        }
        self.save(data)
        return dict(families[key])

    def quarantine_for_candidate(
        self,
        label: Optional[str],
        kind: str,
        product_family: str,
    ) -> Dict[str, Any]:
        data = self.load()
        if not label:
            label = ""
        candidate = data.get("candidates", {}).get(label, {})
        cluster = data.get("clone_clusters", {}).get(candidate.get("clone_cluster_id", ""), {})
        family = data.get("families", {}).get(_family_key(kind, product_family), {})
        manual = data.get("manual_quarantines", {}).get("families", {})

        reasons: List[str] = []
        if _is_candidate_quarantined(candidate):
            reasons.append("candidate_negative_history")
        if _is_cluster_quarantined(cluster):
            reasons.append("clone_cluster_negative_history")
        if _is_family_quarantined(family):
            reasons.append("family_negative_history")
        manual_family = manual.get(_family_key(kind, product_family)) or manual.get(_family_key("*", product_family))
        if manual_family:
            reasons.append("manual_family_quarantine")
        return {
            "blocked": bool(reasons),
            "reasons": reasons,
            "clone_cluster_id": candidate.get("clone_cluster_id"),
            "semantic_fingerprint": candidate.get("semantic_fingerprint"),
        }

    def _ingest_candidate_event(
        self,
        data: Dict[str, Any],
        markers: set[str],
        marker: str,
        label: str,
        kind: str,
        product_family: str,
        path: Optional[str],
        source: str,
        payload: Dict[str, Any],
    ) -> None:
        if marker in markers:
            return
        markers.add(marker)
        metadata = payload.get("metadata", {})
        identity = _candidate_identity(label, kind, product_family, path, source, metadata)
        candidate = data["candidates"].setdefault(
            label,
            {
                "label": label,
                "kind": kind,
                "product_family": product_family,
                "path": path,
                "source": source,
                "candidate_fingerprint": identity["candidate_fingerprint"],
                "semantic_fingerprint": identity["semantic_fingerprint"],
                "clone_cluster_id": identity["clone_cluster_id"],
                "lineage_key": identity["lineage_key"],
                "recipe": identity["recipe"],
                "parent_labels": identity["parent_labels"],
                "first_seen_at": _utc_now_iso(),
                "last_seen_at": _utc_now_iso(),
                "seen_count": 0,
                "local_pass_count": 0,
                "local_reject_count": 0,
                "local_indistinguishable_count": 0,
                "restore_pass_count": 0,
                "locality_fail_count": 0,
                "motif_panel_pass_count": 0,
                "motif_panel_review_count": 0,
                "motif_panel_reject_count": 0,
                "round_portable_count": 0,
                "round_specialist_count": 0,
                "round_reject_count": 0,
                "official_positive_count": 0,
                "official_negative_count": 0,
                "best_estimated_edge": None,
                "worst_estimated_edge": None,
                "best_official_profit_delta": None,
                "worst_official_profit_delta": None,
                "latest_official_record": None,
                "latest_promotion_decision": None,
                "latest_local_suite_verdict": None,
                "latest_restore_verdict": None,
                "latest_round_verdict": None,
                "latest_panel_decision": None,
                "latest_estimated_edge": None,
                "latest_fresh_session_id": None,
                "latest_fresh_at": None,
                "latest_fresh_local_suite_verdict": None,
                "latest_fresh_round_verdict": None,
                "latest_fresh_panel_decision": None,
                "latest_fresh_promotion_decision": None,
                "latest_fresh_estimated_edge": None,
                "latest_fresh_metrics": {},
                "latest_fresh_reasons": [],
                "latest_fresh_panel_degraded": False,
                "reason_counts": {},
            },
        )
        candidate["last_seen_at"] = _utc_now_iso()
        candidate["kind"] = kind
        candidate["product_family"] = product_family
        candidate["path"] = path
        candidate["source"] = source
        candidate["candidate_fingerprint"] = identity["candidate_fingerprint"]
        candidate["semantic_fingerprint"] = identity["semantic_fingerprint"]
        candidate["clone_cluster_id"] = identity["clone_cluster_id"]
        candidate["lineage_key"] = identity["lineage_key"]
        candidate["recipe"] = identity["recipe"]
        candidate["parent_labels"] = identity["parent_labels"]
        candidate["seen_count"] += 1

        suite_verdict = payload.get("suite_verdict")
        candidate["latest_local_suite_verdict"] = suite_verdict
        if suite_verdict in {"eligible_for_official_batch", "self_check_pass", "needs_human_review"}:
            candidate["local_pass_count"] += 1
        elif suite_verdict == "reject_local":
            candidate["local_reject_count"] += 1
        elif suite_verdict == "indistinguishable_local":
            candidate["local_indistinguishable_count"] += 1

        restore_verdict = payload.get("restore_verdict")
        candidate["latest_restore_verdict"] = restore_verdict
        if restore_verdict in {"eligible_for_official_batch", "needs_human_review", "self_check_pass"}:
            candidate["restore_pass_count"] += 1

        estimated_edge = payload.get("estimated_edge")
        candidate["latest_estimated_edge"] = estimated_edge
        if estimated_edge is not None:
            edge = float(estimated_edge)
            candidate["best_estimated_edge"] = edge if candidate["best_estimated_edge"] is None else max(
                float(candidate["best_estimated_edge"]),
                edge,
            )
            candidate["worst_estimated_edge"] = edge if candidate["worst_estimated_edge"] is None else min(
                float(candidate["worst_estimated_edge"]),
                edge,
            )

        if isinstance(metadata, dict):
            if metadata.get("locality_pass") is False:
                candidate["locality_fail_count"] += 1

            panel = metadata.get("motif_activation_panel") or {}
            if isinstance(panel, dict):
                decision = panel.get("decision")
                candidate["latest_panel_decision"] = decision
                if decision == "pass":
                    candidate["motif_panel_pass_count"] += 1
                elif decision == "review":
                    candidate["motif_panel_review_count"] += 1
                elif decision == "reject":
                    candidate["motif_panel_reject_count"] += 1
                for reason in panel.get("fail_reasons", []):
                    self._reason_count(candidate, reason)

            round_aware = metadata.get("round_aware") or {}
            if isinstance(round_aware, dict):
                verdict = round_aware.get("verdict")
                candidate["latest_round_verdict"] = verdict
                if verdict in {"portable_upgrade", "self_check_pass"}:
                    candidate["round_portable_count"] += 1
                elif verdict == "round2_specialist":
                    candidate["round_specialist_count"] += 1
                elif verdict == "reject_local":
                    candidate["round_reject_count"] += 1
                for reason in round_aware.get("reasons", []):
                    self._reason_count(candidate, reason)

            promotion = metadata.get("promotion") or {}
            if isinstance(promotion, dict):
                candidate["latest_promotion_decision"] = promotion.get("decision")
                for reason in promotion.get("reasons", []):
                    self._reason_count(candidate, reason)

            for veto in metadata.get("trust_vetoes", []):
                if isinstance(veto, dict):
                    self._reason_count(candidate, veto.get("code"))

        for reason in payload.get("main_risks", []):
            self._reason_count(candidate, reason)
        for reason in payload.get("reasons", []):
            self._reason_count(candidate, reason)

        official = payload.get("official")
        if isinstance(official, dict):
            candidate["latest_official_record"] = official
            profit_delta = official.get("median_profit_delta_vs_baseline")
            if profit_delta is not None:
                delta = float(profit_delta)
                candidate["best_official_profit_delta"] = delta if candidate["best_official_profit_delta"] is None else max(
                    float(candidate["best_official_profit_delta"]),
                    delta,
                )
                candidate["worst_official_profit_delta"] = delta if candidate["worst_official_profit_delta"] is None else min(
                    float(candidate["worst_official_profit_delta"]),
                    delta,
                )
            if _official_positive(official):
                candidate["official_positive_count"] += 1
            else:
                candidate["official_negative_count"] += 1

        observation = payload.get("observation_context", {})
        if not isinstance(observation, dict):
            observation = {}
        fresh_observed = bool(observation.get("idea_fresh") or observation.get("round_fresh") or isinstance(official, dict))
        if fresh_observed:
            panel = metadata.get("motif_activation_panel") or {}
            round_aware = metadata.get("round_aware") or {}
            promotion = metadata.get("promotion") or {}
            fresh_reasons = []
            fresh_reasons.extend(payload.get("main_risks", []))
            fresh_reasons.extend(payload.get("reasons", []))
            if isinstance(round_aware, dict):
                fresh_reasons.extend(round_aware.get("reasons", []))
            if isinstance(panel, dict):
                fresh_reasons.extend(panel.get("fail_reasons", []))
            candidate["latest_fresh_session_id"] = str(observation.get("session_id") or "")
            candidate["latest_fresh_at"] = _utc_now_iso()
            candidate["latest_fresh_local_suite_verdict"] = suite_verdict
            candidate["latest_fresh_round_verdict"] = round_aware.get("verdict") if isinstance(round_aware, dict) else None
            candidate["latest_fresh_panel_decision"] = panel.get("decision") if isinstance(panel, dict) else None
            candidate["latest_fresh_promotion_decision"] = promotion.get("decision") if isinstance(promotion, dict) else None
            candidate["latest_fresh_estimated_edge"] = estimated_edge
            candidate["latest_fresh_metrics"] = dict(metadata.get("fresh_metrics", {})) if isinstance(metadata, dict) else {}
            candidate["latest_fresh_reasons"] = _dedupe([str(item) for item in fresh_reasons if item])
            candidate["latest_fresh_panel_degraded"] = bool(
                observation.get("panel_degraded")
                or (isinstance(panel, dict) and panel.get("degraded"))
            )

        family = data["families"].setdefault(
            _family_key(kind, product_family),
            {
                "kind": kind,
                "product_family": product_family,
                "seen_count": 0,
                "local_pass_count": 0,
                "local_reject_count": 0,
                "motif_panel_pass_count": 0,
                "motif_panel_reject_count": 0,
                "round_portable_count": 0,
                "round_reject_count": 0,
                "official_positive_count": 0,
                "official_negative_count": 0,
            },
        )
        family["seen_count"] += 1
        family["local_pass_count"] += int(
            candidate["local_pass_count"] > 0 and suite_verdict in {"eligible_for_official_batch", "self_check_pass", "needs_human_review"}
        )
        family["local_reject_count"] += int(suite_verdict == "reject_local")
        family_panel = metadata.get("motif_activation_panel") if isinstance(metadata, dict) else {}
        if family_panel is None:
            family_panel = {}
        family_round = metadata.get("round_aware") if isinstance(metadata, dict) else {}
        if family_round is None:
            family_round = {}
        family["motif_panel_pass_count"] += int(isinstance(family_panel, dict) and family_panel.get("decision") == "pass")
        family["motif_panel_reject_count"] += int(isinstance(family_panel, dict) and family_panel.get("decision") == "reject")
        family["round_portable_count"] += int(
            isinstance(family_round, dict) and family_round.get("verdict") in {"portable_upgrade", "self_check_pass"}
        )
        family["round_reject_count"] += int(isinstance(family_round, dict) and family_round.get("verdict") == "reject_local")
        family["official_positive_count"] += int(isinstance(official, dict) and _official_positive(official))
        family["official_negative_count"] += int(isinstance(official, dict) and not _official_positive(official))

        cluster = data["clone_clusters"].setdefault(
            identity["clone_cluster_id"],
            {
                "clone_cluster_id": identity["clone_cluster_id"],
                "semantic_fingerprint": identity["semantic_fingerprint"],
                "recipe": identity["recipe"],
                "product_family": product_family,
                "kind": kind,
                "labels": [],
                "seen_count": 0,
                "local_pass_count": 0,
                "local_reject_count": 0,
                "round_portable_count": 0,
                "round_reject_count": 0,
                "official_positive_count": 0,
                "official_negative_count": 0,
            },
        )
        if label not in cluster["labels"]:
            cluster["labels"].append(label)
            cluster["labels"].sort()
        cluster["seen_count"] += 1
        cluster["local_pass_count"] += int(suite_verdict in {"eligible_for_official_batch", "self_check_pass", "needs_human_review"})
        cluster["local_reject_count"] += int(suite_verdict == "reject_local")
        cluster["round_portable_count"] += int(
            isinstance(family_round, dict) and family_round.get("verdict") in {"portable_upgrade", "self_check_pass"}
        )
        cluster["round_reject_count"] += int(isinstance(family_round, dict) and family_round.get("verdict") == "reject_local")
        cluster["official_positive_count"] += int(isinstance(official, dict) and _official_positive(official))
        cluster["official_negative_count"] += int(isinstance(official, dict) and not _official_positive(official))

        data["applied_markers"] = sorted(markers)

    def _reason_count(self, candidate: Dict[str, Any], reason: Any) -> None:
        text = str(reason)
        if not text:
            return
        counts = candidate.setdefault("reason_counts", {})
        counts[text] = int(counts.get(text, 0)) + 1

    def _empty(self) -> Dict[str, Any]:
        return {
            "schema_version": 3,
            "updated_at": _utc_now_iso(),
            "applied_markers": [],
            "candidates": {},
            "families": {},
            "clone_clusters": {},
            "manual_quarantines": {"families": {}, "labels": {}},
            "official_run_index": {},
            "local_search_telemetry": [],
        }


def _stable_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def _family_key(kind: str, product_family: str) -> str:
    return f"{product_family}|{kind}"


def _candidate_rank_score(history: Dict[str, Any]) -> float:
    return (
        8.0 * float(history.get("official_positive_count", 0))
        + 3.0 * float(history.get("local_pass_count", 0))
        + 2.5 * float(history.get("round_portable_count", 0))
        + 2.0 * float(history.get("motif_panel_pass_count", 0))
        - 10.0 * float(history.get("official_negative_count", 0))
        - 5.0 * float(history.get("round_reject_count", 0))
        - 4.0 * float(history.get("local_reject_count", 0))
        - 4.0 * float(history.get("motif_panel_reject_count", 0))
    )


def _normalize_radius_shape(value: str) -> str:
    normalized = str(value or "flat").strip().lower()
    if normalized in {"flat", "linear", "steep"}:
        return normalized
    return "flat"


def _radius_penalty(tier: int, radius_shape: str) -> float:
    distance = max(0, int(tier) - 1)
    if distance == 0:
        return 0.0
    normalized = _normalize_radius_shape(radius_shape)
    if normalized == "linear":
        return 14.0 * distance
    if normalized == "steep":
        return 18.0 * (distance**2)
    return 0.0


def _descendant_depths(anchor_label: str, metadata_cache: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    children_by_parent: Dict[str, set[str]] = {}
    for label, metadata in metadata_cache.items():
        parent_labels = {str(item) for item in metadata.get("parent_labels", []) if item}
        for parent_label in parent_labels:
            children_by_parent.setdefault(parent_label, set()).add(label)
    depths: Dict[str, int] = {}
    frontier: deque[tuple[str, int]] = deque([(anchor_label, 0)])
    while frontier:
        current_label, current_depth = frontier.popleft()
        next_depth = current_depth + 1
        for child_label in sorted(children_by_parent.get(current_label, set())):
            if child_label in depths and depths[child_label] <= next_depth:
                continue
            depths[child_label] = next_depth
            frontier.append((child_label, next_depth))
    return depths


def _negative_neighbor_profile(history: Dict[str, Any]) -> Dict[str, Any]:
    fresh_profile = _fresh_profile_from_history(history)
    reasons: List[str] = []
    if _is_candidate_quarantined(history):
        reasons.append("quarantined")
    if int(history.get("official_negative_count", 0)) > int(history.get("official_positive_count", 0)):
        reasons.append("official_negative_bias")
    if int(history.get("round_reject_count", 0)) > int(history.get("round_portable_count", 0)):
        reasons.append("round_negative_bias")
    if int(history.get("local_reject_count", 0)) > int(history.get("local_pass_count", 0)):
        reasons.append("local_negative_bias")
    if fresh_profile["negative_score"] > fresh_profile["positive_score"]:
        reasons.append("fresh_negative_bias")
    if str(history.get("latest_promotion_decision") or "") == "reject":
        reasons.append("promotion_reject")
    is_negative = (
        "quarantined" in reasons
        or "official_negative_bias" in reasons
        or len(reasons) >= 2
    )
    return {"is_negative": is_negative, "reasons": reasons}


def _control_diff(recommended: Dict[str, Any], resolved: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    diff: Dict[str, Dict[str, Any]] = {}
    for key in sorted(set(recommended) | set(resolved)):
        if recommended.get(key) != resolved.get(key):
            diff[key] = {
                "recommended": recommended.get(key),
                "resolved": resolved.get(key),
            }
    return diff


def _most_common_int(values: List[int], default: int) -> int:
    counts: Dict[int, int] = {}
    for value in values:
        counts[int(value)] = counts.get(int(value), 0) + 1
    if not counts:
        return default
    return sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)[0][0]


def _most_common_str(values: List[str], default: str) -> str:
    counts: Dict[str, int] = {}
    for value in values:
        normalized = _normalize_radius_shape(value)
        counts[normalized] = counts.get(normalized, 0) + 1
    if not counts:
        return default
    return sorted(counts.items(), key=lambda item: (item[1], item[0]), reverse=True)[0][0]


def _local_search_event_outcome(event: Dict[str, Any], candidates: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    generated = [str(label) for label in event.get("generated_labels", []) if label]
    positive_labels: List[str] = []
    negative_labels: List[str] = []
    unresolved_labels: List[str] = []
    for label in generated:
        history = candidates.get(label, {})
        if not history:
            unresolved_labels.append(label)
            continue
        positive = _positive_neighbor_profile(history)
        negative = _negative_neighbor_profile(history)
        if positive["is_positive"]:
            positive_labels.append(label)
        elif negative["is_negative"]:
            negative_labels.append(label)
        else:
            unresolved_labels.append(label)
    return {
        "event_id": event.get("event_id"),
        "anchor_label": event.get("anchor_label"),
        "generated_count": len(generated),
        "positive_count": len(positive_labels),
        "negative_count": len(negative_labels),
        "unresolved_count": len(unresolved_labels),
        "positive_labels": positive_labels,
        "negative_labels": negative_labels,
        "unresolved_labels": unresolved_labels,
    }


def _positive_neighbor_profile(history: Dict[str, Any]) -> Dict[str, Any]:
    fresh_profile = _fresh_profile_from_history(history)
    reasons: List[str] = []
    if int(history.get("official_positive_count", 0)) > 0:
        reasons.append("official_positive")
    if str(history.get("latest_promotion_decision") or "") in {"promote", "wait_official"}:
        reasons.append("promotion_positive")
    if int(history.get("round_portable_count", 0)) > int(history.get("round_reject_count", 0)):
        reasons.append("round_portable_bias")
    if int(history.get("local_pass_count", 0)) > int(history.get("local_reject_count", 0)):
        reasons.append("local_positive_bias")
    if fresh_profile["positive_score"] > fresh_profile["negative_score"]:
        reasons.append("fresh_positive_bias")
    is_positive = (
        "official_positive" in reasons
        or "promotion_positive" in reasons
        or len(reasons) >= 2
    )
    return {"is_positive": is_positive, "reasons": reasons}


def _official_positive(record: Dict[str, Any]) -> bool:
    profit_delta = record.get("median_profit_delta_vs_baseline")
    q1_delta = record.get("q1_like_profit_delta_vs_baseline")
    drawdown_delta = record.get("median_max_drawdown_delta_vs_baseline")
    return (
        profit_delta is not None
        and q1_delta is not None
        and drawdown_delta is not None
        and float(profit_delta) >= 0.0
        and float(q1_delta) >= 0.0
        and float(drawdown_delta) <= 0.0
    )


def _candidate_identity(
    label: str,
    kind: str,
    product_family: str,
    path: Optional[str],
    source: str,
    metadata: Any,
) -> Dict[str, Any]:
    durable_metadata = metadata if isinstance(metadata, dict) else {}
    file_metadata = candidate_metadata_for_path(Path(path)) if path else {}
    combined = {**file_metadata, **durable_metadata}
    parent_labels = [str(item) for item in combined.get("parent_labels", []) if item]
    recipe = str(combined.get("recipe") or kind or "candidate")
    lineage_key = str(combined.get("lineage_key") or _lineage_key(recipe, parent_labels, product_family))
    semantic_fingerprint = str(
        combined.get("semantic_fingerprint")
        or _semantic_fingerprint(path, recipe, kind, product_family, parent_labels, combined.get("components", {}))
    )
    clone_cluster_id = str(
        combined.get("clone_cluster_id")
        or f"cluster_{hashlib.sha1(_stable_json({'fp': semantic_fingerprint, 'recipe': recipe, 'family': product_family}).encode('utf-8')).hexdigest()[:16]}"
    )
    return {
        "candidate_fingerprint": _candidate_fingerprint(label, kind, product_family, path, source),
        "semantic_fingerprint": semantic_fingerprint,
        "clone_cluster_id": clone_cluster_id,
        "lineage_key": lineage_key,
        "recipe": recipe,
        "parent_labels": parent_labels,
    }


def _candidate_fingerprint(
    label: str,
    kind: str,
    product_family: str,
    path: Optional[str],
    source: str,
) -> str:
    return _stable_json(
        {
            "label": label,
            "kind": kind,
            "product_family": product_family,
            "path": path,
            "source": source,
            "path_sha256": _sha256_file(path),
        }
    )


def _semantic_fingerprint(
    path: Optional[str],
    recipe: str,
    kind: str,
    product_family: str,
    parent_labels: List[str],
    components: Any,
) -> str:
    payload = {
        "recipe": recipe,
        "kind": kind,
        "product_family": product_family,
        "parent_labels": sorted(parent_labels),
        "components": components if isinstance(components, dict) else {},
        "structure": _normalized_trader_structure(path),
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _normalized_trader_structure(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    candidate_path = Path(path)
    if not candidate_path.exists() or not candidate_path.is_file():
        return {}
    try:
        tree = ast.parse(candidate_path.read_text())
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {"path_sha256": _sha256_file(path)}
    trader = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trader"), None)
    if trader is None:
        return {"path_sha256": _sha256_file(path)}
    methods: List[Dict[str, Any]] = []
    for node in trader.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        body_shape = ast.dump(node, include_attributes=False)
        methods.append(
            {
                "name": node.name,
                "shape_sha1": hashlib.sha1(body_shape.encode("utf-8")).hexdigest()[:16],
                "self_calls": sorted(_self_calls(node)),
            }
        )
    return {"methods": methods}


def _self_calls(node: ast.FunctionDef) -> List[str]:
    calls: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        if not isinstance(child.func, ast.Attribute):
            continue
        if isinstance(child.func.value, ast.Name) and child.func.value.id == "self":
            calls.add(child.func.attr)
    return sorted(calls)


def _lineage_key(recipe: str, parent_labels: List[str], product_family: str) -> str:
    return hashlib.sha1(
        _stable_json({"recipe": recipe, "parents": sorted(parent_labels), "family": product_family}).encode("utf-8")
    ).hexdigest()


def _is_candidate_quarantined(candidate: Dict[str, Any]) -> bool:
    return (
        int(candidate.get("official_negative_count", 0)) > 0
        and int(candidate.get("official_positive_count", 0)) == 0
    ) or (
        int(candidate.get("local_reject_count", 0)) >= 2 and int(candidate.get("round_reject_count", 0)) > 0
    )


def _is_cluster_quarantined(cluster: Dict[str, Any]) -> bool:
    return (
        int(cluster.get("official_negative_count", 0)) > 0
        and int(cluster.get("official_positive_count", 0)) == 0
    ) or (
        int(cluster.get("local_reject_count", 0)) >= 2 and int(cluster.get("round_reject_count", 0)) > 0
    )


def _is_family_quarantined(family: Dict[str, Any]) -> bool:
    return (
        int(family.get("official_negative_count", 0)) >= 2
        and int(family.get("official_positive_count", 0)) == 0
    ) or (
        int(family.get("local_reject_count", 0)) >= 3 and int(family.get("round_reject_count", 0)) > 0
    )


def _candidate_metadata_snapshot(spec: CandidateSpec) -> Dict[str, Any]:
    metadata = candidate_metadata_for_path(Path(spec.path))
    return metadata if isinstance(metadata, dict) else {}


def _is_fresh_snapshot(snapshot: Any) -> bool:
    if not isinstance(snapshot, dict):
        return False
    freshness = str(snapshot.get("freshness") or snapshot.get("source") or "").strip().lower()
    return freshness.startswith("fresh")


def _fresh_profile_from_history(history: Dict[str, Any]) -> Dict[str, Any]:
    suite_verdict = str(history.get("latest_fresh_local_suite_verdict") or "")
    round_verdict = str(history.get("latest_fresh_round_verdict") or "")
    panel_decision = str(history.get("latest_fresh_panel_decision") or "")
    fresh_metrics = history.get("latest_fresh_metrics", {})
    min_median = _safe_float(fresh_metrics.get("min_median_total_pnl_delta"))
    min_q1 = _safe_float(fresh_metrics.get("min_q1_total_pnl_delta"))
    drawdown = _safe_float(fresh_metrics.get("worst_median_max_drawdown_delta"))
    positive_score = 0.0
    negative_score = 0.0
    if suite_verdict in {"eligible_for_official_batch", "self_check_pass", "needs_human_review"}:
        positive_score += 2.0
    elif suite_verdict == "reject_local":
        negative_score += 2.0
    if round_verdict in {"portable_upgrade", "self_check_pass"}:
        positive_score += 2.5
    elif round_verdict == "round2_specialist":
        positive_score += 1.0
    elif round_verdict == "reject_local":
        negative_score += 2.5
    if panel_decision == "pass":
        positive_score += 1.5
    elif panel_decision == "reject":
        negative_score += 1.5
    if bool(history.get("latest_fresh_panel_degraded")):
        negative_score += 2.0
    if min_median is not None and min_median < 0.0:
        negative_score += 1.0
    if min_q1 is not None and min_q1 < 0.0:
        negative_score += 1.5
    if drawdown is not None and drawdown > 0.0:
        negative_score += 1.0
    return {
        "session_id": history.get("latest_fresh_session_id"),
        "observed_at": history.get("latest_fresh_at"),
        "suite_verdict": history.get("latest_fresh_local_suite_verdict"),
        "round_verdict": history.get("latest_fresh_round_verdict"),
        "panel_decision": history.get("latest_fresh_panel_decision"),
        "panel_degraded": bool(history.get("latest_fresh_panel_degraded")),
        "estimated_edge": history.get("latest_fresh_estimated_edge"),
        "metrics": dict(fresh_metrics) if isinstance(fresh_metrics, dict) else {},
        "reasons": list(history.get("latest_fresh_reasons", [])),
        "positive_score": positive_score,
        "negative_score": negative_score,
        "net_score": positive_score - negative_score,
    }


def _cumulative_profile_from_history(history: Dict[str, Any]) -> Dict[str, Any]:
    positive_score = (
        3.0 * float(history.get("official_positive_count", 0))
        + 2.0 * float(history.get("round_portable_count", 0))
        + 1.5 * float(history.get("local_pass_count", 0))
        + 1.0 * float(history.get("motif_panel_pass_count", 0))
    )
    negative_score = (
        3.0 * float(history.get("official_negative_count", 0))
        + 2.0 * float(history.get("round_reject_count", 0))
        + 1.5 * float(history.get("local_reject_count", 0))
        + 1.0 * float(history.get("motif_panel_reject_count", 0))
    )
    return {
        "official_positive_count": history.get("official_positive_count", 0),
        "official_negative_count": history.get("official_negative_count", 0),
        "round_portable_count": history.get("round_portable_count", 0),
        "round_reject_count": history.get("round_reject_count", 0),
        "local_pass_count": history.get("local_pass_count", 0),
        "local_reject_count": history.get("local_reject_count", 0),
        "motif_panel_pass_count": history.get("motif_panel_pass_count", 0),
        "motif_panel_reject_count": history.get("motif_panel_reject_count", 0),
        "positive_score": positive_score,
        "negative_score": negative_score,
        "net_score": positive_score - negative_score,
    }


def _why_ranked_fresh_vs_cumulative(
    history: Dict[str, Any],
    fresh: Dict[str, Any],
    cumulative: Dict[str, Any],
) -> List[str]:
    why: List[str] = []
    if float(fresh.get("net_score", 0.0)) > 0.0 and float(cumulative.get("net_score", 0.0)) <= 0.0:
        why.append("fresh_positive_overrides_cumulative_negative")
    if float(cumulative.get("net_score", 0.0)) > 0.0 and float(fresh.get("net_score", 0.0)) <= 0.0:
        why.append("cumulative_positive_conflicts_with_fresh_negative")
    if int(history.get("official_negative_count", 0)) > 0:
        why.append("cumulative_official_negative")
    if str(history.get("latest_fresh_round_verdict") or "") in {"portable_upgrade", "self_check_pass"}:
        why.append("fresh_round_portable")
    if str(history.get("latest_fresh_local_suite_verdict") or "") in {"eligible_for_official_batch", "self_check_pass"}:
        why.append("fresh_local_pass")
    if str(history.get("latest_fresh_local_suite_verdict") or "") == "reject_local":
        why.append("fresh_local_reject")
    if str(history.get("latest_fresh_round_verdict") or "") == "reject_local":
        why.append("fresh_round_reject")
    if bool(history.get("latest_fresh_panel_degraded")):
        why.append("fresh_panel_degraded")
    return _dedupe(why)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dedupe(values: List[str]) -> List[str]:
    seen: set[str] = set()
    ordered: List[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _sha256_file(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    candidate_path = Path(path)
    if not candidate_path.exists() or not candidate_path.is_file():
        return None
    return hashlib.sha256(candidate_path.read_bytes()).hexdigest()
