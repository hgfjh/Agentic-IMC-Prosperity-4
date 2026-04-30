"""Durable session and artifact storage for research runs.

Research sessions are meant to survive client disconnects, Windows file locks,
and long detached workers. This module keeps the on-disk manifest format small
and explicit so the MCP server can recover what happened without relying on
process memory.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def stable_json(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=None, separators=(",", ":"), sort_keys=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


FILE_IO_RETRY_DELAYS_SECONDS = (0.025, 0.05, 0.10, 0.20, 0.40)


@dataclass
class CandidateRecord:
    """One candidate on the frontier or in a session report."""

    candidate_id: str
    label: str
    name: str
    hypothesis: str
    candidate_path: str
    kind: str
    suite_verdict: str
    restore_verdict: str
    estimated_edge: Optional[float]
    diversification_score: Optional[float]
    confidence: Optional[float]
    main_risks: List[str]
    evidence_summary: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentRecord:
    """One generated/evaluated experiment and the artifact paths it produced."""

    experiment_id: str
    experiment_kind: str
    fingerprint: str
    dataset_hash: str
    command: List[str]
    script_path: str
    dataset_scope: Dict[str, Any]
    artifact_paths: Dict[str, str]
    summary: str
    created_at: str
    validation_baseline: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    cache_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SessionState:
    """The persisted manifest for one research session."""

    schema_version: int
    session_id: str
    status: str
    session_role: str
    objective: str
    products: List[str]
    baseline_ids: List[str]
    constraints: Dict[str, Any]
    dataset_scope: Dict[str, Any]
    max_candidates_per_batch: int
    next_action: str
    last_summary: str
    created_at: str
    updated_at: str
    guidance_log: List[str] = field(default_factory=list)
    candidate_frontier: List[CandidateRecord] = field(default_factory=list)
    rejected_candidates: List[Dict[str, Any]] = field(default_factory=list)
    experiments: List[ExperimentRecord] = field(default_factory=list)
    evidence_snapshots: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    generated_batches: List[Dict[str, Any]] = field(default_factory=list)


class ResearchSessionStore:
    """Filesystem-backed store for manifests, artifacts, and cache files."""

    def __init__(self, root: Path) -> None:
        """Create the root directory if it does not exist."""
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def session_dir(self, session_id: str) -> Path:
        """Return the directory that owns one session manifest and artifacts."""
        return self.root / session_id

    def session_path(self, session_id: str) -> Path:
        """Return the manifest path for one session."""
        return self.session_dir(session_id) / "manifest.json"

    def artifact_dir(self, session_id: str) -> Path:
        """Return and create the artifact directory for one session."""
        path = self.session_dir(session_id) / "artifacts"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def cache_dir(self) -> Path:
        """Return and create the shared artifact cache directory."""
        path = self.root / "_artifact_cache"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def create(
        self,
        objective: str,
        products: List[str],
        session_role: str = "mixed",
        baseline_ids: Optional[List[str]] = None,
        constraints: Optional[Dict[str, Any]] = None,
        dataset_scope: Optional[Dict[str, Any]] = None,
        max_candidates_per_batch: int = 5,
    ) -> SessionState:
        """Create a new paused session and persist its initial manifest."""
        now = utc_now_iso()
        session = SessionState(
            schema_version=4,
            session_id=uuid4().hex[:12],
            status="paused",
            session_role=session_role,
            objective=objective,
            products=products,
            baseline_ids=baseline_ids or [],
            constraints=constraints or {},
            dataset_scope=dataset_scope or {},
            max_candidates_per_batch=max_candidates_per_batch,
            next_action="continue_session",
            last_summary="Session created. Frontier not yet hydrated.",
            created_at=now,
            updated_at=now,
        )
        self.save(session)
        return session

    def load(self, session_id: str) -> SessionState:
        """Load one session manifest with retry/backoff."""
        path = self.session_path(session_id)
        data = self.read_json_with_retry(path)
        return self._session_from_dict(data)

    def save(self, session: SessionState) -> None:
        """Persist a session manifest atomically."""
        session.updated_at = utc_now_iso()
        path = self.session_path(session.session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.write_json_atomic(path, self._session_to_dict(session))

    def write_json_atomic(self, path: Path, payload: Any) -> None:
        """Write JSON via temp-file replace with retry for transient locks."""
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=2, sort_keys=True)
        last_error: Optional[BaseException] = None
        for attempt in range(len(FILE_IO_RETRY_DELAYS_SECONDS) + 1):
            temp_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
            try:
                temp_path.write_text(text)
                temp_path.replace(path)
                return
            except OSError as exc:
                last_error = exc
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
                if attempt >= len(FILE_IO_RETRY_DELAYS_SECONDS):
                    raise
                time.sleep(FILE_IO_RETRY_DELAYS_SECONDS[attempt])
        if last_error is not None:
            raise last_error

    def read_json_with_retry(self, path: Path) -> Any:
        """Read JSON with retry for half-written files or transient locks."""
        last_error: Optional[BaseException] = None
        for attempt in range(len(FILE_IO_RETRY_DELAYS_SECONDS) + 1):
            try:
                return json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt >= len(FILE_IO_RETRY_DELAYS_SECONDS):
                    raise
                time.sleep(FILE_IO_RETRY_DELAYS_SECONDS[attempt])
        if last_error is not None:
            raise last_error
        raise FileNotFoundError(path)

    def compute_experiment_fingerprint(
        self,
        script_path: Path,
        parameters: Dict[str, Any],
        dataset_scope: Dict[str, Any],
    ) -> str:
        payload = {
            "script_path": str(script_path),
            "script_sha256": sha256_file(script_path) if script_path.exists() else None,
            "parameters": parameters,
            "dataset_scope": dataset_scope,
        }
        return sha256_text(stable_json(payload))

    def compute_dataset_hash(self, dataset_scope: Dict[str, Any]) -> str:
        return sha256_text(stable_json(dataset_scope))

    def append_experiment(self, session: SessionState, experiment: ExperimentRecord) -> None:
        session.experiments.append(experiment)
        self.save(session)

    def frontier_by_id(self, session: SessionState) -> Dict[str, CandidateRecord]:
        return {candidate.candidate_id: candidate for candidate in session.candidate_frontier}

    def _session_to_dict(self, session: SessionState) -> Dict[str, Any]:
        data = asdict(session)
        return data

    def _session_from_dict(self, data: Dict[str, Any]) -> SessionState:
        candidates = [CandidateRecord(**candidate) for candidate in data.get("candidate_frontier", [])]
        experiments = [
            ExperimentRecord(
                **{
                    **experiment,
                    "validation_baseline": dict(experiment.get("validation_baseline") or {}),
                    "cache_metadata": dict(experiment.get("cache_metadata") or {}),
                }
            )
            for experiment in data.get("experiments", [])
        ]
        return SessionState(
            schema_version=data["schema_version"],
            session_id=data["session_id"],
            status=data["status"],
            session_role=data.get("session_role", "mixed"),
            objective=data["objective"],
            products=list(data.get("products", [])),
            baseline_ids=list(data.get("baseline_ids", [])),
            constraints=dict(data.get("constraints", {})),
            dataset_scope=dict(data.get("dataset_scope", {})),
            max_candidates_per_batch=int(data.get("max_candidates_per_batch", 5)),
            next_action=data.get("next_action", "continue_session"),
            last_summary=data.get("last_summary", ""),
            created_at=data.get("created_at", utc_now_iso()),
            updated_at=data.get("updated_at", utc_now_iso()),
            guidance_log=list(data.get("guidance_log", [])),
            candidate_frontier=candidates,
            rejected_candidates=list(data.get("rejected_candidates", [])),
            experiments=experiments,
            evidence_snapshots=dict(data.get("evidence_snapshots", {})),
            generated_batches=list(data.get("generated_batches", [])),
        )
