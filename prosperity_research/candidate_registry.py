from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_ROOT = ROOT / "candidates"
GENERATED_CANDIDATES_ROOT = CANDIDATES_ROOT / "generated"
_METADATA_CACHE: Dict[str, Dict[str, Any]] = {}


@dataclass(frozen=True)
class CandidateSpec:
    label: str
    path: str
    thesis: str
    kind: str
    product_family: str
    source: str


CURATED_CANDIDATES: List[CandidateSpec] = [
    CandidateSpec(
        label="anchor_reference",
        path=str(ROOT / "algorithm.py"),
        thesis="Current production anchor reference.",
        kind="reference",
        product_family="mixed",
        source="curated",
    ),
    CandidateSpec(
        label="osmium_stable_subagent",
        path=str(ROOT / "algorithm_osmium_stable_challenger.py"),
        thesis="Full stable-state Osmium model from cross-round signals.",
        kind="full_stable_model",
        product_family="osmium",
        source="curated",
    ),
    CandidateSpec(
        label="old_anchor_family",
        path=str(ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "279742.py"),
        thesis="Prior anchor-family reference from official-like reruns.",
        kind="historical_reference",
        product_family="mixed",
        source="curated",
    ),
    CandidateSpec(
        label="rejected_reserve",
        path=str(ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "295019.py"),
        thesis="Historical rejected reserve family for comparison.",
        kind="historical_reference",
        product_family="mixed",
        source="curated",
    ),
    CandidateSpec(
        label="official_clip_family",
        path=str(ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "320043.py"),
        thesis="Historical official clip-family reference for comparison.",
        kind="historical_reference",
        product_family="mixed",
        source="curated",
    ),
]


def load_candidate_registry(*, repair_generated: bool = False) -> Dict[str, CandidateSpec]:
    if repair_generated:
        normalize_generated_candidate_files()
    registry: Dict[str, CandidateSpec] = {
        candidate.label: candidate for candidate in CURATED_CANDIDATES if Path(candidate.path).exists()
    }

    for path in sorted(CANDIDATES_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        label = _candidate_label_for_path(path)
        if label in registry:
            continue
        metadata = candidate_metadata_for_path(path)
        registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=_infer_thesis(label),
            kind=_infer_kind(label),
            product_family=str(metadata.get("family") or metadata.get("product_family") or _infer_product_family(label)),
            source="synthesized" if GENERATED_CANDIDATES_ROOT in path.parents else "discovered",
        )

    return registry


def list_candidate_specs() -> List[Dict[str, str]]:
    return [asdict(spec) for spec in load_candidate_registry().values()]


def idea_library_candidates() -> List[Dict[str, object]]:
    registry = load_candidate_registry()
    candidates: List[Dict[str, object]] = []
    for spec in registry.values():
        candidates.append(
            {
                "label": spec.label,
                "path": Path(spec.path),
                "thesis": spec.thesis,
                "kind": spec.kind,
            }
        )
    return candidates


def round_aware_candidates() -> Dict[str, Path]:
    registry = load_candidate_registry()
    return {label: Path(spec.path) for label, spec in registry.items()}


def _infer_kind(label: str) -> str:
    if "__mut_" in label:
        return "numeric_mutation"
    if label.startswith("round4_"):
        return "round4_template"
    if label.startswith("round3_"):
        return "round3_template"
    if label.startswith("pepper_carry_exit__"):
        return "campaign_template"
    if label.startswith("pepper_adverse_selection_exit__"):
        return "campaign_template"
    if label.startswith("pepper_inventory_carry_continuation__"):
        return "campaign_template"
    if label.startswith("osmium_execution_first__"):
        return "campaign_template"
    if label.startswith("osmium_spread_state_taker_timing__"):
        return "campaign_template"
    if label.startswith("osmium_passive_to_taker_flip__"):
        return "campaign_template"
    if "_single_motif__" in label:
        return "motif_ablation"
    if "_motif_combo__" in label:
        return "motif_combo"
    if "_leave_one_sleeve_out__" in label or "replace_only_" in label or "_dependency_ablation__" in label:
        return "structural_ablation"
    if label.startswith("mixed_blend__"):
        return "structural_blend"
    if label.startswith("pepper_isolate__") or label.startswith("osmium_isolate__"):
        return "structural_isolate"
    if label.startswith("osmium_"):
        return "osmium_variant"
    if label.startswith("pepper_"):
        return "pepper_variant"
    if "anchor" in label:
        return "anchor_variant"
    return "candidate"


def _infer_product_family(label: str) -> str:
    lowered = label.lower()
    if label.startswith("round4_") or "round4" in lowered:
        return "round4"
    if label.startswith("round3_") or "round3" in lowered or "hydrogel" in lowered or "velvet" in lowered or "vev_" in lowered:
        return "round3"
    if "osmium" in lowered and "pepper" in lowered:
        return "mixed"
    if label.startswith("osmium_") or "osmium" in lowered:
        return "osmium"
    if label.startswith("pepper_") or "pepper" in lowered:
        return "pepper"
    return "mixed"


def _infer_thesis(label: str) -> str:
    return label.replace("_", " ").capitalize() + "."


def _candidate_label_for_path(path: Path) -> str:
    try:
        with path.open("r") as handle:
            for _ in range(4):
                line = handle.readline()
                if not line:
                    break
                if line.startswith("# Candidate Label:"):
                    label = line.split(":", 1)[1].strip()
                    if label:
                        return label
    except OSError:
        pass
    return path.stem


def candidate_label_header(label: str) -> str:
    return f"# Candidate Label: {label}\n"


def candidate_metadata_header(metadata: Dict[str, Any]) -> str:
    return f"# Candidate Metadata: {json.dumps(metadata, sort_keys=True)}\n"


def candidate_metadata_for_path(path: Path) -> Dict[str, Any]:
    cache_key: Optional[str] = None
    try:
        stat = path.stat()
        cache_key = f"{path.resolve()}:{stat.st_mtime_ns}:{stat.st_size}"
        cached = _METADATA_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
    except OSError:
        cache_key = None
    metadata: Dict[str, Any] = {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            for _ in range(12):
                raw_line = handle.readline()
                if not raw_line:
                    break
                line = raw_line.strip()
                if line.startswith("# Candidate Metadata:"):
                    payload = line.split(":", 1)[1].strip()
                    try:
                        parsed = json.loads(payload)
                    except json.JSONDecodeError:
                        parsed = {}
                    if isinstance(parsed, dict):
                        metadata.update(parsed)
                elif line.startswith("# Synthesized from"):
                    parents_text = line.split("from", 1)[1].strip()
                    parents = [item.strip() for item in parents_text.split(",") if item.strip()]
                    if parents:
                        metadata.setdefault("parent_labels", parents)
                elif line.startswith("# Recipe:"):
                    recipe = line.split(":", 1)[1].strip()
                    if recipe:
                        metadata.setdefault("recipe", recipe)
                elif line.startswith("# Family:"):
                    family = line.split(":", 1)[1].strip()
                    if family:
                        metadata.setdefault("family", family)
    except OSError:
        return {}
    if cache_key is not None:
        if len(_METADATA_CACHE) > 4096:
            _METADATA_CACHE.clear()
        _METADATA_CACHE[cache_key] = dict(metadata)
    return metadata


def generated_candidate_path_for_label(label: str) -> Path:
    desired = GENERATED_CANDIDATES_ROOT / f"{label}.py"
    if len(label) <= 160 and len(str(desired)) <= 220:
        return desired
    digest = hashlib.sha1(label.encode("utf-8")).hexdigest()[:12]
    safe_prefix = _safe_label(label)[:96].rstrip("_") or "candidate"
    return GENERATED_CANDIDATES_ROOT / f"{safe_prefix}__{digest}.py"


def generated_candidate_semantic_metadata(
    label: str,
    metadata: Dict[str, Any],
    body: str,
) -> Dict[str, Any]:
    """Return generated-candidate metadata with semantic/cluster identity filled."""
    return _ensure_generated_semantic_metadata(
        GENERATED_CANDIDATES_ROOT / f"{label}.py",
        label,
        metadata,
        body,
    )


def normalize_generated_candidate_files() -> List[Dict[str, str]]:
    updates: List[Dict[str, str]] = []
    GENERATED_CANDIDATES_ROOT.mkdir(parents=True, exist_ok=True)
    for path in sorted(GENERATED_CANDIDATES_ROOT.glob("*.py")):
        logical_label = _candidate_label_for_path(path)
        desired_path = generated_candidate_path_for_label(logical_label)
        try:
            original_body = path.read_text()
        except OSError:
            continue
        expected_header = candidate_label_header(logical_label)
        metadata = candidate_metadata_for_path(path)
        expected_metadata = candidate_metadata_header(metadata) if metadata else ""
        body = original_body
        if not body.startswith(expected_header):
            body = expected_header + body
        metadata = _ensure_generated_semantic_metadata(path, logical_label, metadata, body)
        expected_metadata = candidate_metadata_header(metadata) if metadata else ""
        if expected_metadata and expected_metadata not in body.splitlines(keepends=True)[:3]:
            body = expected_header + expected_metadata + body[len(expected_header) :]
        target_path = desired_path
        existing_same_label = target_path.exists() and _candidate_label_for_path(target_path) == logical_label
        if existing_same_label and target_path != path:
            if not target_path.read_text().startswith(expected_header):
                target_path.write_text(body)
            path.unlink(missing_ok=True)
            updates.append({"label": logical_label, "action": "deduped", "path": str(target_path)})
            continue
        if target_path.exists() and target_path != path and not existing_same_label:
            if body != original_body:
                path.write_text(body)
                updates.append({"label": logical_label, "action": "header_added_conflict", "path": str(path)})
            continue
        if target_path != path:
            target_path.write_text(body)
            path.unlink(missing_ok=True)
            updates.append({"label": logical_label, "action": "renamed", "path": str(target_path)})
            continue
        if body != original_body:
            path.write_text(body)
            updates.append({"label": logical_label, "action": "header_added", "path": str(path)})
    return updates


def _ensure_generated_semantic_metadata(
    path: Path,
    label: str,
    metadata: Dict[str, Any],
    body: str,
) -> Dict[str, Any]:
    if GENERATED_CANDIDATES_ROOT not in path.parents:
        return metadata
    repaired = dict(metadata)
    parents = [str(item) for item in repaired.get("parent_labels", []) if item]
    if not parents:
        parents = _parents_from_headers(body)
        if parents:
            repaired["parent_labels"] = parents
    recipe = str(repaired.get("recipe") or _infer_kind(label) or "candidate")
    family = str(repaired.get("family") or _infer_product_family(label))
    components = repaired.get("components", {})
    if not isinstance(components, dict):
        components = {}
        repaired["components"] = components
    semantic = str(repaired.get("semantic_fingerprint") or "")
    if not semantic:
        semantic = _generated_semantic_fingerprint(
            body,
            recipe=recipe,
            family=family,
            kind=_infer_kind(label),
            parent_labels=parents,
            components=components,
        )
        repaired["semantic_fingerprint"] = semantic
        repaired["semantic_fingerprint_version"] = 2
    if not repaired.get("recipe"):
        repaired["recipe"] = recipe
    if not repaired.get("family"):
        repaired["family"] = family
    if not repaired.get("clone_cluster_id"):
        repaired["clone_cluster_id"] = _generated_clone_cluster_id(recipe, family, parents, semantic)
        repaired["clone_cluster_version"] = 2
    if not repaired.get("lineage_key"):
        repaired["lineage_key"] = _generated_lineage_key(recipe, family, parents)
        repaired["lineage_version"] = 1
    return repaired


def _parents_from_headers(body: str) -> List[str]:
    for raw_line in body.splitlines()[:12]:
        line = raw_line.strip()
        if not line.startswith("# Synthesized from"):
            continue
        parents_text = line.split("from", 1)[1].strip()
        return [item.strip() for item in parents_text.split(",") if item.strip()]
    return []


def _generated_semantic_fingerprint(
    body: str,
    *,
    recipe: str,
    family: str,
    kind: str,
    parent_labels: List[str],
    components: Dict[str, Any],
) -> str:
    payload = {
        "recipe": recipe,
        "family": family,
        "kind": kind,
        "parent_labels": sorted(parent_labels),
        "components": components,
        "structure": _generated_trader_structure(body),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def _generated_clone_cluster_id(recipe: str, family: str, parent_labels: List[str], semantic_fingerprint: str) -> str:
    payload = {
        "recipe": recipe,
        "family": family,
        "parent_count": len(parent_labels),
        "semantic_fingerprint": semantic_fingerprint,
    }
    return f"cluster_{hashlib.sha1(json.dumps(payload, sort_keys=True).encode('utf-8')).hexdigest()[:16]}"


def _generated_lineage_key(recipe: str, family: str, parent_labels: List[str]) -> str:
    payload = {"recipe": recipe, "family": family, "parents": sorted(parent_labels)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _generated_trader_structure(body: str) -> Dict[str, Any]:
    source = "\n".join(
        line
        for line in body.splitlines()
        if not line.startswith("# Candidate Label:") and not line.startswith("# Candidate Metadata:")
    )
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"body_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
    trader = next((node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Trader"), None)
    if trader is None:
        return {"body_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest()}
    methods: List[Dict[str, Any]] = []
    for node in trader.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        body_shape = ast.dump(node, include_attributes=False)
        methods.append(
            {
                "name": node.name,
                "shape_sha1": hashlib.sha1(body_shape.encode("utf-8")).hexdigest()[:16],
                "self_calls": sorted(_generated_self_calls(node)),
            }
        )
    return {"methods": methods}


def _generated_self_calls(node: ast.FunctionDef) -> List[str]:
    calls: set[str] = set()
    for child in ast.walk(node):
        if not isinstance(child, ast.Call) or not isinstance(child.func, ast.Attribute):
            continue
        if isinstance(child.func.value, ast.Name) and child.func.value.id == "self":
            calls.add(child.func.attr)
    return sorted(calls)


def _safe_label(label: str) -> str:
    safe = []
    for char in label:
        safe.append(char if char.isalnum() or char == "_" else "_")
    return "".join(safe)
