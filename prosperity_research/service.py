"""Research-session orchestration for the local prosperityResearch MCP server.

This module is intentionally the busiest part of the project. It owns durable
sessions, generated candidate experiments, replay batches, detached workers,
official-log ingestion, and promotion summaries. The MCP wrapper delegates here
so the same logic can be tested directly or run through stdio tooling.
"""

from __future__ import annotations

import csv
import difflib
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .candidate_preflight import preflight_path as preflight_candidate_path
from .candidate_registry import (
    CandidateSpec,
    candidate_label_header,
    generated_candidate_path_for_label,
    generated_candidate_semantic_metadata,
    candidate_metadata_for_path,
    candidate_metadata_header,
    load_candidate_registry,
)
from .contracts import PUBLIC_TOOL_SCHEMAS
from .normalizers import (
    merge_round_aware_artifacts,
    normalize_idea_library_artifact,
    normalize_official_batch_artifact,
    normalize_round_aware_artifact,
    summarize_official_batch,
    summarize_round_aware,
)
from .official_calibration import (
    DEFAULT_OFFICIAL_PROMOTION_CALIBRATION,
    load_official_promotion_calibration,
    promotion_policy_for_round,
    save_official_promotion_calibration,
)
from .promotion import evaluate_promotion, summarize_promotion
from .research_history import LocalSearchControls, ResearchHistoryStore
from .round3 import (
    catalog_round3_replay_artifacts,
    round3_context,
    summarize_round3_official_logs,
)
from .session_store import (
    CandidateRecord,
    ExperimentRecord,
    ResearchSessionStore,
    SessionState,
    sha256_file,
    sha256_text,
    stable_json,
    utc_now_iso,
)
from .synthesizer import (
    _durable_metadata as durable_synthesis_metadata,
    default_parent_labels,
    default_parent_labels_for_mode,
    default_round3_parent_labels,
    synthesize_round3_variants,
    synthesize_variants,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
DEFAULT_SESSION_ROOT = ROOT / "tasks" / "generated" / "sessions"
DEFAULT_HISTORY_LEDGER = DEFAULT_SESSION_ROOT / "global_history_ledger.json"
DEFAULT_SHARED_IDEA_LIBRARY = ROOT / "tasks" / "generated" / "idea_library_summary.json"
DEFAULT_SHARED_ROUND_AWARE = ROOT / "tasks" / "generated" / "round_aware_lane_full_v1.json"
DEFAULT_SHARED_OFFICIAL_PATTERN = ROOT / "tasks" / "generated" / "round_aware_official_pattern_report.json"
DEFAULT_SHARED_OFFICIAL_CALIBRATION = ROOT / "tasks" / "generated" / "local_official_calibration_report.json"
DEFAULT_BASELINE = ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST" / "293705.py"
DEFAULT_OFFICIAL_LOGS_ROOT = ROOT / "PERFORMANCE_LOGS" / "ROUND_2_TEST"
DEFAULT_PRICES_ROOT = ROOT / "ROUND_2"
DEFAULT_ROUND3_ROOT = ROOT / "ROUND_3"
DEFAULT_ROUND4_ROOT = ROOT / "ROUND_4"
DEFAULT_ROUND5_ROOT = ROOT / "ROUND_5"
DEFAULT_ROUND3_OFFICIAL_LOGS_ROOT = ROOT / "PERFORMANCE_LOGS" / "ROUND_3_TEST"
DEFAULT_ROUND4_OFFICIAL_LOGS_ROOT = ROOT / "PERFORMANCE_LOGS" / "ROUND_4_TEST"
DEFAULT_ROUND5_OFFICIAL_LOGS_ROOT = ROOT / "PERFORMANCE_LOGS" / "ROUND_5_TEST"
ROUND3_OFFICIAL_HORIZON_TIMESTAMP = 99900
ROUND4_OFFICIAL_HORIZON_TIMESTAMP = 99900
ROUND5_OFFICIAL_HORIZON_TIMESTAMP = 99900
ROUND5_FULL_HORIZON_TIMESTAMP = 999900
DEFAULT_ROUND_ROOTS = {
    "ROUND_1": ROOT / "ROUND_1",
    "ROUND_2": ROOT / "ROUND_2",
    "ROUND_3": ROOT / "ROUND_3",
    "ROUND_4": ROOT / "ROUND_4",
    "ROUND_5": ROOT / "ROUND_5",
}
DEFAULT_FOCUS_PRODUCT = "ASH_COATED_OSMIUM"
DEFAULT_ARTIFACT_CACHE_MAX_AGE_DAYS = 14
DEFAULT_ARTIFACT_CACHE_MAX_ENTRIES = 128
DEFAULT_ARTIFACT_CACHE_MAX_SIZE_BYTES = 512 * 1024 * 1024
DEFAULT_DETACHED_OPERATION_STALE_SECONDS = 1800.0
DEFAULT_TRADER_DATA_INTERNAL_SAFETY_THRESHOLD = 3500
VERDICT_CONFIDENCE = {
    "self_check_pass": 0.99,
    "eligible_for_official_batch": 0.80,
    "needs_human_review": 0.60,
    "indistinguishable_local": 0.30,
    "reject_local": 0.10,
}


class OperationCancelled(RuntimeError):
    """Raised when a cooperative detached-operation cancel token is observed."""


class ProsperityResearchService:
    """Stateful facade over research sessions, artifacts, and candidate gates."""

    def __init__(
        self,
        store: Optional[ResearchSessionStore] = None,
        shared_idea_library_path: Path = DEFAULT_SHARED_IDEA_LIBRARY,
        shared_round_aware_path: Path = DEFAULT_SHARED_ROUND_AWARE,
        history_store: Optional[ResearchHistoryStore] = None,
    ) -> None:
        self.store = store or ResearchSessionStore(DEFAULT_SESSION_ROOT)
        self.shared_idea_library_path = shared_idea_library_path
        self.shared_round_aware_path = shared_round_aware_path
        self.history_store = history_store or ResearchHistoryStore(DEFAULT_HISTORY_LEDGER)
        self.candidate_registry = load_candidate_registry()
        self.official_promotion_calibration = self._refresh_official_promotion_calibration("reload")
        self.trader_data_internal_safety_threshold = DEFAULT_TRADER_DATA_INTERNAL_SAFETY_THRESHOLD
        self._backfill_history_from_existing_sessions()
        self._refresh_history_identities()
        self._prune_artifact_cache()

    def _trader_data_internal_safety_threshold(
        self,
        payload: Optional[Dict[str, Any]] = None,
        session: Optional[SessionState] = None,
    ) -> int:
        raw_value: Any = None
        if payload is not None:
            raw_value = payload.get("trader_data_internal_safety_threshold")
        if raw_value is None and session is not None:
            raw_value = session.constraints.get("trader_data_internal_safety_threshold")
        if raw_value is None:
            raw_value = getattr(
                self,
                "trader_data_internal_safety_threshold",
                DEFAULT_TRADER_DATA_INTERNAL_SAFETY_THRESHOLD,
            )
        try:
            threshold = int(raw_value)
        except (TypeError, ValueError):
            threshold = DEFAULT_TRADER_DATA_INTERNAL_SAFETY_THRESHOLD
        return max(1, min(50000, threshold))

    def _trader_data_gate_metadata(self, threshold: int) -> Dict[str, Any]:
        return {
            "trader_data_safety_threshold_kind": "internal_promotion_safety_threshold",
            "trader_data_internal_safety_threshold": int(threshold),
            "trader_data_official_architecture_limit_chars": 50000,
            "trader_data_len_comparison": "strictly_less_than_threshold",
        }

    def start_or_resume_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Create a durable research session or reopen an existing manifest."""
        self._validate_required("start_or_resume_session", payload)
        session_id = payload.get("session_id")
        if session_id:
            session = self.store.load(session_id)
            summary = f"Resumed session {session.session_id}. {session.last_summary}"
        else:
            session = self.store.create(
                objective=payload["objective"],
                products=list(payload["products"]),
                session_role=self._normalize_session_role(payload.get("session_role")),
                baseline_ids=list(payload.get("baseline_ids", [])),
                constraints=dict(payload.get("constraints", {})),
                dataset_scope=dict(payload.get("dataset_scope", {})),
                max_candidates_per_batch=int(payload.get("max_candidates_per_batch", 5)),
            )
            summary = session.last_summary

        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "objective": session.objective,
            "products": session.products,
            "dataset_scope": session.dataset_scope,
            "next_action": session.next_action,
            "summary": summary,
        }

    def continue_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Advance one research session step, detaching when requested.

        This is the broad "do the next useful thing" entry point. It keeps the
        manifest current, avoids duplicating an already-running operation, and
        records cancellation/failure as explicit session state.
        """
        self._validate_required("continue_session", payload)
        session = self.store.load(payload["session_id"])
        active_operation = self._refresh_active_operation(session)
        detached_worker = bool(payload.get("_internal_detached_worker"))
        operation_fingerprint = self._operation_fingerprint("continue_session", payload)
        if bool(payload.get("detach")) and not detached_worker:
            if active_operation is not None and active_operation.get("status") == "running":
                if active_operation.get("fingerprint") == operation_fingerprint:
                    return self._detached_operation_response(session, active_operation, reused=True)
                raise ValueError(
                    f"Session {session.session_id} already has running operation {active_operation.get('operation_id')}"
                )
            return self._start_detached_continue_session(session, payload, operation_fingerprint)
        if (
            not detached_worker
            and active_operation is not None
            and active_operation.get("status") == "running"
            and active_operation.get("fingerprint") == operation_fingerprint
        ):
            return self._detached_operation_response(session, active_operation, reused=True)
        operation = self._begin_operation(
            session,
            tool_name="continue_session",
            payload=payload,
            fingerprint=operation_fingerprint,
            detached=detached_worker,
            operation_id=str(payload.get("_operation_id") or ""),
        )
        try:
            response = self._continue_session_inline(session, payload, operation)
        except OperationCancelled as exc:
            self._complete_operation(session, operation, status="cancelled", summary=str(exc), error=str(exc))
            return {
                "session_id": session.session_id,
                "status": "cancelled",
                "summary": str(exc),
                "next_action": "get_session_status",
            }
        except Exception as exc:
            self._complete_operation(session, operation, status="failed", summary=str(exc), error=str(exc))
            raise
        completed_session = self.store.load(session.session_id)
        self._complete_operation(
            completed_session,
            operation,
            status="completed",
            summary=response.get("summary", "Operation completed."),
        )
        return response

    def run_alpha_autoresearch_loop(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run a fixed-budget generate/evaluate/keep-discard loop."""
        self._validate_required("run_alpha_autoresearch_loop", payload)
        session = self.store.load(payload["session_id"])
        active_operation = self._refresh_active_operation(session)
        detached_worker = bool(payload.get("_internal_detached_worker"))
        operation_fingerprint = self._operation_fingerprint("run_alpha_autoresearch_loop", payload)
        if bool(payload.get("detach")) and not detached_worker:
            if active_operation is not None and active_operation.get("status") == "running":
                if active_operation.get("fingerprint") == operation_fingerprint:
                    return self._detached_operation_response(session, active_operation, reused=True)
                raise ValueError(
                    f"Session {session.session_id} already has running operation {active_operation.get('operation_id')}"
                )
            return self._start_detached_operation(
                session,
                tool_name="run_alpha_autoresearch_loop",
                payload=payload,
                fingerprint=operation_fingerprint,
            )
        if (
            not detached_worker
            and active_operation is not None
            and active_operation.get("status") == "running"
            and active_operation.get("fingerprint") == operation_fingerprint
        ):
            return self._detached_operation_response(session, active_operation, reused=True)
        operation = self._begin_operation(
            session,
            tool_name="run_alpha_autoresearch_loop",
            payload=payload,
            fingerprint=operation_fingerprint,
            detached=detached_worker,
            operation_id=str(payload.get("_operation_id") or ""),
        )
        try:
            response = self._run_alpha_autoresearch_loop_inline(session, payload, operation)
        except OperationCancelled as exc:
            cancelled_session = self.store.load(session.session_id)
            self._complete_operation(cancelled_session, operation, status="cancelled", summary=str(exc), error=str(exc))
            return {
                "session_id": session.session_id,
                "status": "cancelled",
                "summary": str(exc),
                "next_action": "get_session_status",
            }
        except Exception as exc:
            failed_session = self.store.load(session.session_id)
            self._complete_operation(failed_session, operation, status="failed", summary=str(exc), error=str(exc))
            raise
        completed_session = self.store.load(session.session_id)
        self._complete_operation(
            completed_session,
            operation,
            status="completed",
            summary=str(response.get("summary") or "Alpha autoresearch loop completed."),
        )
        return response

    def _run_alpha_autoresearch_loop_inline(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        operation: Dict[str, Any],
    ) -> Dict[str, Any]:
        max_iterations = max(1, int(payload.get("max_iterations", 3)))
        max_total_seconds = float(payload.get("max_total_runtime_seconds") or 0.0)
        continuous_agent_autoresearch = bool(payload.get("continuous_agent_autoresearch", False))
        if continuous_agent_autoresearch and max_total_seconds <= 0.0:
            raise ValueError("continuous_agent_autoresearch requires max_total_runtime_seconds")
        deadline = time.monotonic() + max_total_seconds if max_total_seconds > 0.0 else None
        policy = self._prepare_alpha_autoresearch_policy(session, payload)
        self._checkpoint_operation(
            session,
            operation,
            phase="alpha_policy",
            summary=f"Alpha autoresearch policy ready for {max_iterations} iterations.",
            step_index=0,
            extra={"progress": {"iteration": 0, "max_iterations": max_iterations}},
        )
        baseline_state = self._alpha_autoresearch_frontier_state(session)
        best_state = dict(baseline_state.get("best_candidate") or {})
        best_score = float(best_state.get("robust_score", float("-inf"))) if best_state else float("-inf")
        iterations: List[Dict[str, Any]] = []
        stopped_reason = "max_iterations"
        no_frontier_change_stop_count = max(1, int(payload.get("no_frontier_change_stop_count") or 2))
        repeated_cache_stop_count = max(1, int(payload.get("repeated_cache_stop_count") or 2))
        empty_generated_labels_stop_count = max(1, int(payload.get("empty_generated_labels_stop_count") or 1))
        no_frontier_change_count = 0
        repeated_algorithm_cache_count = 0
        empty_generated_labels_count = 0
        last_algorithm_cache_fingerprint = ""
        algorithm_cache_recovery_count = 0
        suppress_algorithm_experiments_reason = ""

        for iteration_index in range(max_iterations):
            self._raise_if_operation_cancelled(session, operation)
            if deadline is not None and time.monotonic() >= deadline:
                stopped_reason = "max_total_runtime_seconds"
                break

            before_state = self._alpha_autoresearch_frontier_state(self.store.load(session.session_id))
            before_signature = self._alpha_autoresearch_frontier_signature(before_state)
            step_payload = self._alpha_autoresearch_continue_payload(
                session,
                payload,
                iteration_index=iteration_index,
                policy=policy,
            )
            if no_frontier_change_count > 0:
                step_payload = self._alpha_generator_expansion_payload(
                    session,
                    step_payload,
                    stall_count=no_frontier_change_count,
                    policy=policy,
                )
            if suppress_algorithm_experiments_reason:
                step_payload = self._alpha_generator_expansion_payload(
                    session,
                    step_payload,
                    stall_count=max(algorithm_cache_recovery_count, no_frontier_change_count, 1),
                    policy=policy,
                )
                step_payload["algorithm_experiments_suppressed"] = {
                    "reason": suppress_algorithm_experiments_reason,
                    "action": "widen_generator_before_retrying_algorithm_lane",
                    "recovery_count": algorithm_cache_recovery_count,
                }
            started_at = utc_now_iso()
            self._checkpoint_operation(
                self.store.load(session.session_id),
                operation,
                phase="alpha_iteration",
                summary=f"Alpha autoresearch iteration {iteration_index + 1}/{max_iterations} started.",
                step_index=iteration_index + 1,
                extra={
                    "progress": {
                        "iteration": iteration_index + 1,
                        "max_iterations": max_iterations,
                        "best_score": best_score,
                    }
                },
            )
            try:
                algorithm_experiment_response = None
                algorithm_experiment_payload = None
                if (
                    not suppress_algorithm_experiments_reason
                    and self._alpha_autoresearch_should_run_algorithm_experiments(session, payload)
                ):
                    self._checkpoint_operation(
                        self.store.load(session.session_id),
                        operation,
                        phase="algorithm_experiments",
                        summary=f"Iteration {iteration_index + 1}: running bounded algorithm experiments.",
                        step_index=iteration_index + 1,
                    )
                    self._raise_if_operation_cancelled(self.store.load(session.session_id), operation)
                    algorithm_experiment_payload = self._alpha_autoresearch_algorithm_experiment_payload(session, payload)
                    algorithm_experiment_response = self.run_algorithm_autoresearch_experiments(
                        algorithm_experiment_payload
                    )
                active = self.store.load(session.session_id)
                response = self._continue_session_inline(active, step_payload, operation)
                algorithm_next_action = None
                if algorithm_experiment_response is not None:
                    best_algorithm = (
                        algorithm_experiment_response.get("best_variant", {})
                        if isinstance(algorithm_experiment_response.get("best_variant"), dict)
                        else {}
                    )
                    if (
                        best_algorithm
                        and best_algorithm.get("variant_key") != "baseline_current"
                        and best_algorithm.get("ratchet_decision") == "keep"
                    ):
                        algorithm_next_action = "request_patch_plan"
                        algorithm_session = self.store.load(session.session_id)
                        algorithm_session.next_action = algorithm_next_action
                        self.store.save(algorithm_session)
                    response = {
                        **response,
                        "algorithm_experiments": algorithm_experiment_response.get("summary"),
                        "algorithm_experiment_best": algorithm_experiment_response.get("best_variant"),
                    }
                    if algorithm_next_action:
                        response = {
                            **response,
                            "next_action": algorithm_next_action,
                            "algorithm_next_action": algorithm_next_action,
                        }
                if (
                    algorithm_experiment_payload is not None
                    and 3 in self._algorithm_experiment_rounds(self.store.load(session.session_id), algorithm_experiment_payload)
                    and self._alpha_autoresearch_bool(payload, "run_round3_replay_batch", True)
                ):
                    self._checkpoint_operation(
                        self.store.load(session.session_id),
                        operation,
                        phase="round3_replay",
                        summary=f"Iteration {iteration_index + 1}: running explicit Round 3 replay gate.",
                        step_index=iteration_index + 1,
                    )
                    self._raise_if_operation_cancelled(self.store.load(session.session_id), operation)
                    replay_labels = self._alpha_autoresearch_replay_candidate_labels(session.session_id)
                    if replay_labels:
                        round3_replay = self.run_round3_replay_batch(
                            {
                                "session_id": session.session_id,
                                "_operation_id": operation.get("operation_id"),
                                "candidate_labels": replay_labels,
                                "queue_shares": payload.get("queue_shares") or [0.10, 0.25, 0.50],
                                "include_taker": True,
                                "include_day2_q25": True,
                                "timestamp_max": payload.get("timestamp_max") or ROUND3_OFFICIAL_HORIZON_TIMESTAMP,
                                "trader_data_internal_safety_threshold": payload.get("trader_data_internal_safety_threshold"),
                                "timeout_seconds": payload.get("timeout_seconds") or 45,
                                "response_mode": "artifact_only",
                            }
                        )
                        response = {**response, "round3_replay_batch": round3_replay.get("summary")}
                    else:
                        response = {
                            **response,
                            "round3_replay_batch": "Round 3 replay skipped: no concrete candidate labels; algorithm.py fallback disabled.",
                        }
                error = None
            except Exception as exc:
                response = {
                    "session_id": session.session_id,
                    "status": "failed",
                    "summary": str(exc),
                    "next_action": "continue_session",
                }
                error = {"type": exc.__class__.__name__, "message": str(exc)}
            session = self.store.load(session.session_id)
            after_state = self._alpha_autoresearch_frontier_state(session)
            after_signature = self._alpha_autoresearch_frontier_signature(after_state)
            decision = self._alpha_autoresearch_iteration_decision(
                before_state,
                after_state,
                best_score=best_score,
                min_score_delta=float(payload.get("min_score_delta") or 0.0),
                crashed=error is not None,
            )
            if decision["status"] == "keep" and decision.get("best_candidate"):
                best_state = dict(decision["best_candidate"])
                best_score = float(best_state.get("robust_score", best_score))
            if "replay_label_set_changed" in response:
                semantic_progress_changed = self._alpha_semantic_progress_changed(before_state, after_state)
                has_generated_labels = bool(after_state.get("latest_generated_label_count"))
                frontier_changed = bool(response.get("replay_label_set_changed")) and (
                    semantic_progress_changed or not has_generated_labels
                )
            else:
                semantic_progress_changed = self._alpha_semantic_progress_changed(before_state, after_state)
                frontier_changed = before_signature != after_signature or bool(response.get("frontier_changed"))
            no_frontier_change_count = 0 if frontier_changed else no_frontier_change_count + 1
            algorithm_dedup_status = (
                str(algorithm_experiment_response.get("dedup_status") or "")
                if isinstance(algorithm_experiment_response, dict)
                else ""
            )
            algorithm_cache_fingerprint = (
                str(algorithm_experiment_response.get("dedup_fingerprint") or "")
                if isinstance(algorithm_experiment_response, dict)
                else ""
            )
            if algorithm_dedup_status == "hit":
                if algorithm_cache_fingerprint and algorithm_cache_fingerprint == last_algorithm_cache_fingerprint:
                    repeated_algorithm_cache_count += 1
                else:
                    repeated_algorithm_cache_count = 1
                    last_algorithm_cache_fingerprint = algorithm_cache_fingerprint
            else:
                repeated_algorithm_cache_count = 0
            if bool(response.get("empty_generated_labels")):
                empty_generated_labels_count += 1
            else:
                empty_generated_labels_count = 0
            self._checkpoint_operation(
                session,
                operation,
                phase="iteration_decision",
                summary=f"Iteration {iteration_index + 1} decision={decision['status']} reason={decision['reason']}.",
                step_index=iteration_index + 1,
                extra={
                    "progress": {
                        "iteration": iteration_index + 1,
                        "max_iterations": max_iterations,
                        "best_score": best_score,
                        "no_frontier_change_count": no_frontier_change_count,
                        "repeated_algorithm_cache_count": repeated_algorithm_cache_count,
                        "empty_generated_labels_count": empty_generated_labels_count,
                    }
                },
            )
            stop_trigger = None
            algorithm_cache_recovery = None
            if repeated_algorithm_cache_count >= repeated_cache_stop_count:
                if (
                    continuous_agent_autoresearch
                    and self._alpha_continuous_budget_has_validation_slice(payload, deadline=deadline)
                ):
                    algorithm_cache_recovery_count += 1
                    suppress_algorithm_experiments_reason = "repeated_cached_algorithm_result"
                    algorithm_cache_recovery = {
                        "action": "suppress_duplicate_algorithm_lane_and_widen_generator",
                        "reason": "algorithm experiment cache fingerprint repeated while continuous budget remained",
                        "repeated_algorithm_cache_count": repeated_algorithm_cache_count,
                        "repeated_cache_stop_count": repeated_cache_stop_count,
                        "recovery_count": algorithm_cache_recovery_count,
                        "next_iteration": iteration_index + 2 if iteration_index + 1 < max_iterations else None,
                        "next_iteration_strategy": "force_fresh_generator_expansion",
                    }
                    response = {
                        **response,
                        "algorithm_cache_recovery": algorithm_cache_recovery,
                        "frontier_changed": bool(response.get("frontier_changed")),
                    }
                else:
                    stop_trigger = "repeated_cached_algorithm_result"
            elif empty_generated_labels_count >= empty_generated_labels_stop_count:
                stop_trigger = (
                    "agent_recipes_required_after_empty_generation"
                    if continuous_agent_autoresearch
                    else "empty_generated_labels"
                )
            elif no_frontier_change_count >= no_frontier_change_stop_count:
                stop_trigger = "no_frontier_change"
            iterations.append(
                {
                    "iteration": iteration_index + 1,
                    "started_at": started_at,
                    "completed_at": utc_now_iso(),
                    "status": decision["status"],
                    "reason": decision["reason"],
                    "best_before": before_state.get("best_candidate"),
                    "best_after": after_state.get("best_candidate"),
                    "best_so_far": dict(best_state) if best_state else None,
                    "frontier_changed": frontier_changed,
                    "semantic_progress_changed": semantic_progress_changed,
                    "semantic_coverage_before": self._alpha_semantic_coverage_summary(before_state),
                    "semantic_coverage_after": self._alpha_semantic_coverage_summary(after_state),
                    "frontier_signature_before": before_signature,
                    "frontier_signature_after": after_signature,
                    "no_frontier_change_count": no_frontier_change_count,
                    "replay_label_set_changed": response.get("replay_label_set_changed"),
                    "replay_fingerprint": response.get("replay_fingerprint"),
                    "algorithm_dedup_status": algorithm_dedup_status or None,
                    "algorithm_dedup_fingerprint": algorithm_cache_fingerprint or None,
                    "repeated_algorithm_cache_count": repeated_algorithm_cache_count,
                    "algorithm_cache_recovery": algorithm_cache_recovery,
                    "algorithm_experiments_suppressed": step_payload.get("algorithm_experiments_suppressed"),
                    "empty_generated_labels": bool(response.get("empty_generated_labels")),
                    "empty_generated_labels_count": empty_generated_labels_count,
                    "stop_trigger": stop_trigger,
                    "continue_payload": step_payload,
                    "continue_response": response,
                    "error": error,
                }
            )
            if error is not None:
                stopped_reason = "iteration_error"
                if bool(payload.get("stop_on_error", True)):
                    break
            stop_on_promotion = bool(payload.get("stop_on_promotion", not continuous_agent_autoresearch))
            if stop_on_promotion and response.get("next_action") in {
                "request_patch_plan",
                "record_official_batch",
            }:
                stopped_reason = str(response.get("next_action"))
                break
            if stop_trigger is not None:
                stopped_reason = stop_trigger
                break

        terminal_next_action = None
        if stopped_reason in {
            "no_frontier_change",
            "empty_generated_labels",
            "agent_recipes_required_after_empty_generation",
            "repeated_cached_algorithm_result",
        }:
            terminal_next_action = self._alpha_loop_churn_next_action(session, payload, policy, stopped_reason)
        final_state = self._alpha_autoresearch_frontier_state(session)
        self._checkpoint_operation(
            session,
            operation,
            phase="alpha_final",
            summary=f"Alpha autoresearch finalizing after {len(iterations)} iterations.",
            step_index=len(iterations),
            extra={"progress": {"iteration": len(iterations), "max_iterations": max_iterations}},
        )
        if terminal_next_action:
            session.next_action = str(terminal_next_action.get("action") or "expand_generator_recipes_or_parents")
            session.evidence_snapshots["terminal_next_action"] = terminal_next_action
        continuous_contract = self._continuous_agent_budget_contract(
            payload,
            policy,
            deadline=deadline,
            iterations=iterations,
            stopped_reason=stopped_reason,
        )
        artifact = {
            "loop_kind": "alpha_autoresearch_v1",
            "session_id": session.session_id,
            "policy": policy,
            "baseline_state": baseline_state,
            "iterations": iterations,
            "final_state": final_state,
            "best_candidate": dict(best_state) if best_state else final_state.get("best_candidate"),
            "stopped_reason": stopped_reason,
            "terminal_next_action": terminal_next_action,
            "continuous_agent_budget_contract": continuous_contract,
            "source_inspiration": {
                "repo": "https://github.com/karpathy/autoresearch",
                "pattern": "fixed-budget experiment, constrained action surface, append-only log, keep/discard ratchet",
                "alpha_change": "robust score uses OOS, drawdown, promotion, history, and official-transfer gates instead of one replay metric",
            },
            "generated_at": utc_now_iso(),
        }
        artifact_dir = self.store.artifact_dir(session.session_id)
        artifact_path = artifact_dir / f"alpha_autoresearch_loop_{uuid4().hex[:10]}.json"
        artifact_path.write_text(json.dumps(artifact, indent=2, sort_keys=True))
        session.evidence_snapshots["alpha_autoresearch_loop"] = {
            "artifact_path": str(artifact_path),
            "artifact_paths": {"alpha_autoresearch_loop": str(artifact_path)},
            "loop_kind": artifact["loop_kind"],
            "iteration_count": len(iterations),
            "stopped_reason": stopped_reason,
            "best_candidate": artifact["best_candidate"],
            "policy": policy,
            "terminal_next_action": terminal_next_action,
            "continuous_agent_budget_contract": continuous_contract,
            "generated_at": utc_now_iso(),
        }
        session.last_summary = (
            f"Alpha autoresearch loop ran {len(iterations)} iterations; "
            f"stopped_reason={stopped_reason}; "
            f"best={artifact['best_candidate'].get('label') if isinstance(artifact.get('best_candidate'), dict) else None}."
        )
        if terminal_next_action:
            session.last_summary = (
                f"{session.last_summary} Next action: "
                f"{terminal_next_action.get('action')}."
            )
        if continuous_contract.get("should_continue"):
            session.next_action = "propose_more_agent_recipes"
            session.evidence_snapshots["continuous_agent_budget_contract"] = continuous_contract
            session.last_summary = (
                f"{session.last_summary} Continuous agent autoresearch budget remains; "
                "propose fresh agent_recipes and validate again."
            )
        session.status = "paused" if session.status != "awaiting_approval" else session.status
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "loop_kind": artifact["loop_kind"],
            "iteration_count": len(iterations),
            "stopped_reason": stopped_reason,
            "best_candidate": artifact["best_candidate"],
            "policy": policy,
            "artifact_path": str(artifact_path),
            "summary": session.last_summary,
            "next_action": session.next_action,
            "terminal_next_action": terminal_next_action,
            "continuous_agent_budget_contract": continuous_contract,
        }

    def _continuous_agent_budget_contract(
        self,
        payload: Dict[str, Any],
        policy: Dict[str, Any],
        *,
        deadline: Optional[float],
        iterations: List[Dict[str, Any]],
        stopped_reason: str,
    ) -> Dict[str, Any]:
        enabled = bool(payload.get("continuous_agent_autoresearch", False))
        min_slice_seconds = float(
            payload.get("algorithm_experiment_timeout_seconds")
            or payload.get("algorithm_experiment_fixed_time_budget_seconds")
            or 60.0
        )
        remaining_seconds = None if deadline is None else max(0.0, deadline - time.monotonic())
        recipe_labels: List[str] = []
        recipe_fingerprints: List[str] = []
        for recipe in payload.get("agent_recipes") or []:
            if not isinstance(recipe, dict):
                continue
            label = str(recipe.get("label") or "")
            if label:
                recipe_labels.append(label)
            recipe_fingerprints.append(
                sha256_text(
                    stable_json(
                        {
                            "label": label,
                            "hypothesis": recipe.get("hypothesis"),
                            "source": recipe.get("source"),
                            "unified_diff": recipe.get("unified_diff"),
                        }
                    )
                )
            )
        should_continue = bool(enabled and remaining_seconds is not None and remaining_seconds >= min_slice_seconds)
        last_iteration = iterations[-1] if iterations else {}
        last_coverage = (
            last_iteration.get("semantic_coverage_after", {})
            if isinstance(last_iteration.get("semantic_coverage_after"), dict)
            else {}
        )
        return {
            "contract_kind": "continuous_agent_autoresearch_budget_loop_v1",
            "enabled": enabled,
            "deadline_required": True,
            "repeat_until": "deadline_or_budget_exhausted",
            "proposal_input": "agent_recipes",
            "validation_tool": "run_algorithm_autoresearch_experiments",
            "remaining_budget_seconds": round(remaining_seconds, 3) if remaining_seconds is not None else None,
            "minimum_remaining_seconds": min_slice_seconds,
            "should_continue": should_continue,
            "next_action": "propose_more_agent_recipes" if should_continue else "stop_budget_exhausted_or_disabled",
            "stopped_reason": stopped_reason,
            "forbidden_duplicate_labels": recipe_labels,
            "prior_recipe_fingerprints": recipe_fingerprints,
            "forbidden_semantic_fingerprints": list(last_coverage.get("semantic_fingerprints", [])),
            "forbidden_clone_cluster_ids": list(last_coverage.get("clone_cluster_ids", [])),
            "required_product_family_coverage": {
                "already_seen": list(last_coverage.get("product_families", [])),
                "instruction": "new agent_recipes must add semantic or product-family coverage; clone/no-op labels do not count as progress",
            },
            "artifact_summary_for_next_recipe": {
                "last_iteration": last_iteration.get("iteration"),
                "last_status": last_iteration.get("status"),
                "last_reason": last_iteration.get("reason"),
                "last_algorithm_dedup_status": last_iteration.get("algorithm_dedup_status"),
                "last_stop_trigger": last_iteration.get("stop_trigger"),
                "last_semantic_progress_changed": last_iteration.get("semantic_progress_changed"),
            },
            "outer_agent_obligation": (
                "If should_continue is true, draft fresh non-duplicate agent_recipes from artifact evidence "
                "with new semantic/product coverage; clone/no-op labels are no progress, "
                "and call run_algorithm_autoresearch_experiments or run_alpha_autoresearch_loop again with remaining budget."
            ),
            "policy_round": policy.get("round"),
        }

    def _alpha_loop_churn_next_action(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        policy: Dict[str, Any],
        stopped_reason: str,
    ) -> Dict[str, Any]:
        round_name = str(policy.get("round") or self._dataset_scope_round(session) or "UNKNOWN")
        current_variants = int(payload.get("synthesis_max_variants") or session.constraints.get("synthesis_max_variants") or 0)
        recommended_variants = max(current_variants + 2, current_variants * 2 if current_variants else 8)
        state = self._alpha_autoresearch_frontier_state(session)
        coverage = self._alpha_semantic_coverage_summary(state)
        reason_by_stop = {
            "no_frontier_change": "Alpha loop stopped because frontier/replay fingerprint did not change.",
            "empty_generated_labels": "Alpha loop stopped because generator/evaluation produced no concrete candidate labels.",
            "agent_recipes_required_after_empty_generation": (
                "Alpha loop produced no concrete template labels; direct agent_recipes are required to use remaining budget."
            ),
            "repeated_cached_algorithm_result": "Alpha loop stopped because algorithm experiment cache fingerprint repeated.",
        }
        needs_agent_recipes = stopped_reason == "agent_recipes_required_after_empty_generation"
        action_name = "propose_more_agent_recipes" if needs_agent_recipes else "expand_generator_recipes_or_parents"
        recommended_actions = [
            "propose fresh non-duplicate agent_recipes with source or unified_diff",
            "validate them through run_algorithm_autoresearch_experiments with remaining budget",
            "register kept variants before replay or official rerun bundling",
            "avoid replaying empty template batches until concrete labels exist",
        ] if needs_agent_recipes else [
            "run synthesize_candidate_variants with wider synthesis_max_variants",
            "run generate_around_candidate from a different anchor/parent cluster",
            "widen recipe_budget_controls or unblock capped recipe families",
            "run bounded run_algorithm_autoresearch_experiments as a separate side lane only after fresh labels are nonempty",
        ]
        suggested_overrides = {
            "auto_synthesize": False if needs_agent_recipes else True,
            "evaluate_latest_synthesized_only": True,
            "synthesis_max_variants": recommended_variants,
            "synthesis_mode": payload.get("synthesis_mode") or "auto",
            "recipe_budget_controls": payload.get("recipe_budget_controls") or {},
            "run_algorithm_experiments": True,
            "algorithm_experiment_total_runtime_seconds": payload.get("algorithm_experiment_total_runtime_seconds") or 180.0,
            "algorithm_experiment_rounds": payload.get("algorithm_experiment_rounds")
            or ([5] if round_name == "ROUND_5" else [3, 4]),
            "semantic_blocklist": coverage.get("semantic_fingerprints", []),
            "clone_cluster_blocklist": coverage.get("clone_cluster_ids", []),
            "required_product_family_coverage": {
                "already_seen": coverage.get("product_families", []),
                "instruction": "widen to a product/family not represented by latest generated coverage when possible",
            },
        }
        if needs_agent_recipes:
            suggested_overrides["continuous_agent_autoresearch"] = True
            suggested_overrides["agent_recipes"] = "fresh_non_duplicate_required"
        action = {
            "action": action_name,
            "reason": reason_by_stop.get(stopped_reason, "Alpha loop stopped due to churn."),
            "stopped_reason": stopped_reason,
            "round": round_name,
            "recommended_actions": recommended_actions,
            "forbidden_semantic_fingerprints": coverage.get("semantic_fingerprints", []),
            "forbidden_clone_cluster_ids": coverage.get("clone_cluster_ids", []),
            "latest_product_family_coverage": coverage.get("product_families", []),
            "suggested_payload_overrides": suggested_overrides,
            "generated_at": utc_now_iso(),
        }
        session.next_action = action_name
        session.evidence_snapshots["terminal_next_action"] = action
        session.last_summary = (
            f"{session.last_summary} Next action: {action_name} "
            f"before replaying {round_name} again."
        ).strip()
        return action

    def _prepare_alpha_autoresearch_policy(self, session: SessionState, payload: Dict[str, Any]) -> Dict[str, Any]:
        scope_before = dict(session.dataset_scope)
        scope_after, scope_notes = self._alpha_autoresearch_oos_scope(session)
        session.dataset_scope = scope_after
        if payload.get("iteration_runtime_ms") is not None:
            session.constraints["max_runtime_ms"] = int(payload["iteration_runtime_ms"])
        if payload.get("candidate_batch_size") is not None:
            session.max_candidates_per_batch = max(1, int(payload["candidate_batch_size"]))
        self.store.save(session)
        round_name = self._dataset_scope_round(session)
        return {
            "policy_kind": "alpha_autoresearch_oos_v1",
            "action_surface": "candidate_synthesis_and_existing_eval_harness_only",
            "fixed_iteration_runtime_ms": int(session.constraints.get("max_runtime_ms") or 300000),
            "max_iterations": max(1, int(payload.get("max_iterations", 3))),
            "primary_metric": "robust_candidate_score",
            "keep_rule": "keep only if best robust score improves; never erase failed attempts",
            "discard_rule": "discard is non-destructive and means no robust frontier advance",
            "stability_stop_rules": {
                "no_frontier_change_stop_count": max(1, int(payload.get("no_frontier_change_stop_count") or 2)),
                "repeated_cache_stop_count": max(1, int(payload.get("repeated_cache_stop_count") or 2)),
                "empty_generated_labels_stop_count": max(1, int(payload.get("empty_generated_labels_stop_count") or 1)),
                "stale_operation_timeout_seconds": float(
                    payload.get("stale_operation_timeout_seconds") or DEFAULT_DETACHED_OPERATION_STALE_SECONDS
                ),
            },
            "round": round_name,
            "dataset_scope_before": scope_before,
            "dataset_scope_after": dict(session.dataset_scope),
            "scope_notes": scope_notes,
            "holdout_lockbox": bool(self._dataset_scope_holdout_days(session)) and round_name != "ROUND_3",
            "round3_replay_gate_required": round_name == "ROUND_3",
            "round4_replay_gate_required": round_name == "ROUND_4",
            "round4_counterparty_policy": self._round4_counterparty_policy() if round_name == "ROUND_4" else {},
            "lane_policy": {
                "generator_lane": "force synthesis or use latest synthesized labels before replay",
                "evaluation_lane": "replay concrete candidate labels only; no algorithm.py fallback",
                "algorithm_experiment_lane": "optional bounded variant lane, separate from generated-candidate replay",
                "continuous_agent_loop": "outer agent must keep proposing fresh agent_recipes and validating them until wall-clock budget is exhausted",
                "churn_recovery": "on repeated algorithm cache hits with budget remaining, suppress the duplicate algorithm lane and widen the generator internally before returning control",
            },
            "algorithm_experiment_lane": {
                "enabled_by_default": False,
                "tool": "run_algorithm_autoresearch_experiments",
                "candidate_source": "algorithm.py",
                "agent_recipe_surface": "agent_recipes[] with label plus source or unified_diff",
                "continuous_budget_contract": {
                    "enabled": bool(payload.get("continuous_agent_autoresearch")),
                    "outer_agent_obligation": "propose a new agent_recipe, call run_algorithm_autoresearch_experiments with remaining fixed budget, read artifact, then repeat until remaining budget is below one validation slice",
                    "minimum_remaining_seconds": float(payload.get("algorithm_experiment_timeout_seconds") or 60.0),
                },
                "metrics": ["final_total_pnl", "sharpe_proxy", "sortino_proxy", "max_day_drawdown"],
                "keep_rule": "candidate must improve robust risk-adjusted score and pass holdout safety checks",
            },
            "novelty_visible": True,
            "negative_memory_visible": True,
            "inspired_by": "https://github.com/karpathy/autoresearch",
        }

    def _alpha_autoresearch_oos_scope(self, session: SessionState) -> tuple[Dict[str, Any], List[str]]:
        scope = dict(session.dataset_scope)
        notes: List[str] = []
        round_name = self._dataset_scope_round(session)
        if round_name is None:
            objective = session.objective.lower()
            round5_hint = any(token in objective for token in ("round 5", "round_5", "round5", "factor", "pca"))
            round4_hint = any(token in objective for token in ("round 4", "round_4", "round4", "counterpart", "mark "))
            round_name = "ROUND_5" if round5_hint else ("ROUND_4" if round4_hint else "ROUND_2")
            scope["round"] = round_name
            notes.append(
                "defaulted_empty_round_to_round5_for_factor_objective"
                if round5_hint
                else (
                    "defaulted_empty_round_to_round4_for_counterparty_objective"
                    if round4_hint
                    else "defaulted_empty_round_to_round2_for_existing_mcp_harness"
                )
            )
        if round_name == "ROUND_3":
            notes.append("round3_uses_replay_and_official_context_instead_of_legacy_day_split")
            return scope, notes
        if round_name == "ROUND_4":
            raw_days = self._normalize_day_list(scope.get("days"))
            discovery_days = self._normalize_day_list(scope.get("discovery_days"))
            holdout_days = self._normalize_day_list(scope.get("holdout_days"))
            if not discovery_days:
                discovery_days = raw_days[:-1] if len(raw_days) > 1 else ["day_1", "day_2"]
                scope["discovery_days"] = discovery_days
                notes.append("round4_defaulted_counterparty_discovery_days")
            if not holdout_days:
                holdout_days = raw_days[-1:] if len(raw_days) > 1 else ["day_3"]
                scope["holdout_days"] = holdout_days
                notes.append("round4_defaulted_counterparty_holdout_day")
            notes.append("round4_reuses_round3_product_surface_and_adds_counterparty_identity_gate")
            return scope, notes
        if round_name == "ROUND_5":
            raw_days = self._normalize_day_list(scope.get("days"))
            discovery_days = self._normalize_day_list(scope.get("discovery_days"))
            holdout_days = self._normalize_day_list(scope.get("holdout_days"))
            if not discovery_days:
                discovery_days = raw_days[:-1] if len(raw_days) > 1 else ["day_2", "day_3"]
                scope["discovery_days"] = discovery_days
                notes.append("round5_defaulted_discovery_days")
            if not holdout_days:
                holdout_days = raw_days[-1:] if len(raw_days) > 1 else ["day_4"]
                scope["holdout_days"] = holdout_days
                notes.append("round5_defaulted_holdout_day")
            notes.append("round5_uses_all_product_replay_and_algorithm_agent_recipes")
            return scope, notes

        defaults = {
            "ROUND_1": (["day_-2", "day_-1"], ["day_0"]),
            "ROUND_2": (["day_-1", "day_0"], ["day_1"]),
        }
        discovery_default, holdout_default = defaults.get(round_name, ([], []))
        raw_days = self._normalize_day_list(scope.get("days"))
        discovery_days = self._normalize_day_list(scope.get("discovery_days"))
        holdout_days = self._normalize_day_list(scope.get("holdout_days"))
        if not discovery_days:
            if len(raw_days) > 1:
                discovery_days = raw_days[:-1]
                notes.append("split_explicit_days_last_day_as_holdout")
            else:
                discovery_days = discovery_default
                notes.append("defaulted_discovery_days")
            if discovery_days:
                scope["discovery_days"] = discovery_days
        if not holdout_days:
            if len(raw_days) > 1:
                holdout_days = raw_days[-1:]
            else:
                holdout_days = holdout_default
            if holdout_days:
                scope["holdout_days"] = holdout_days
                notes.append("defaulted_holdout_days")
        return scope, notes

    def _alpha_autoresearch_continue_payload(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        iteration_index: int,
        policy: Dict[str, Any],
    ) -> Dict[str, Any]:
        round_name = self._dataset_scope_round(session)

        continue_payload: Dict[str, Any] = {
            "session_id": session.session_id,
            "max_steps": 1,
            "approval_mode": str(payload.get("approval_mode") or "auto"),
            "refresh_mode": "force_fresh" if self._alpha_autoresearch_bool(payload, "force_fresh", True) else "auto",
            "auto_synthesize": self._alpha_autoresearch_bool(payload, "auto_synthesize", True),
            "evaluate_latest_synthesized_only": self._alpha_autoresearch_bool(payload, "evaluate_latest_synthesized_only", True),
            "candidate_batch_size": int(payload.get("candidate_batch_size") or session.max_candidates_per_batch),
            "synthesis_max_variants": int(
                payload.get("synthesis_max_variants")
                or max(2, min(6, int(payload.get("candidate_batch_size") or session.max_candidates_per_batch)))
            ),
            "synthesis_mode": payload.get("synthesis_mode") or "auto",
            "include_rejected_candidates": bool(payload.get("include_rejected_candidates", False)),
            "include_historical_controls": bool(payload.get("include_historical_controls", False)),
            "allow_quarantined": bool(payload.get("allow_quarantined", False)),
            "guidance": (
                f"alpha_autoresearch iteration {iteration_index + 1}: fixed budget "
                f"{policy.get('fixed_iteration_runtime_ms')} ms; optimize robust OOS score; "
                "preserve negative evidence."
            ),
        }
        if payload.get("focus_family") is not None:
            continue_payload["focus_family"] = payload.get("focus_family")
        if payload.get("exclude_labels"):
            continue_payload["exclude_labels"] = list(payload.get("exclude_labels") or [])
        if payload.get("recipe_budget_controls") is not None:
            continue_payload["recipe_budget_controls"] = payload.get("recipe_budget_controls")
        if round_name == "ROUND_3":
            continue_payload["run_round3_replay_batch"] = self._alpha_autoresearch_bool(payload, "run_round3_replay_batch", True)
            continue_payload["queue_shares"] = list(payload.get("queue_shares") or [0.10, 0.25, 0.50])
            continue_payload["timeout_seconds"] = float(payload.get("timeout_seconds") or 45.0)
            continue_payload["response_mode"] = "artifact_only"
        elif round_name == "ROUND_4":
            continue_payload["run_round_aware"] = False
            continue_payload["run_round4_replay_batch"] = self._alpha_autoresearch_bool(payload, "run_round4_replay_batch", True)
            continue_payload["queue_shares"] = list(payload.get("queue_shares") or [0.0, 0.25, 0.50])
            continue_payload["timestamp_max"] = payload.get("timestamp_max") or ROUND4_OFFICIAL_HORIZON_TIMESTAMP
            continue_payload["market_trade_lag"] = int(payload.get("market_trade_lag") or 1)
            continue_payload["deep_pair_proxy_fills"] = False
            continue_payload["timeout_seconds"] = float(payload.get("timeout_seconds") or 60.0)
            continue_payload["response_mode"] = "artifact_only"
        elif round_name == "ROUND_5":
            continue_payload["run_round_aware"] = False
            continue_payload["run_round5_replay_batch"] = self._alpha_autoresearch_bool(payload, "run_round5_replay_batch", True)
            continue_payload["queue_shares"] = list(payload.get("queue_shares") or [0.0, 0.25])
            continue_payload["timestamp_max"] = payload.get("timestamp_max") or ROUND5_FULL_HORIZON_TIMESTAMP
            continue_payload["market_trade_lag"] = int(payload.get("market_trade_lag") or 1)
            continue_payload["timeout_seconds"] = float(payload.get("timeout_seconds") or 90.0)
            continue_payload["response_mode"] = "artifact_only"
        else:
            continue_payload["run_round_aware"] = self._alpha_autoresearch_bool(payload, "run_round_aware", True)
        return continue_payload

    def _alpha_generator_expansion_payload(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        stall_count: int,
        policy: Dict[str, Any],
    ) -> Dict[str, Any]:
        expanded = dict(payload)
        current_variants = int(expanded.get("synthesis_max_variants") or 0)
        if current_variants <= 0:
            current_variants = max(2, min(6, session.max_candidates_per_batch))
        widened_variants = min(24, max(current_variants + 2 * stall_count, current_variants * 2))
        controls = dict(expanded.get("recipe_budget_controls") or {})
        controls.pop("blocked_recipes", None)
        controls.pop("blocked_recipe_families", None)
        expansion = {
            "strategy": "stall_recovery_generator_expansion",
            "reason": "previous alpha iteration had no frontier or replay fingerprint change",
            "stall_count": stall_count,
            "round": policy.get("round") or self._dataset_scope_round(session),
            "previous_synthesis_max_variants": current_variants,
            "synthesis_max_variants": widened_variants,
            "actions": [
                "force fresh auto synthesis",
                "skip labels already generated in this session",
                "widen template recipe budget",
                "allow parent diversification after recipe pool expands",
            ],
        }
        expanded["auto_synthesize"] = True
        expanded["evaluate_latest_synthesized_only"] = True
        expanded["refresh_mode"] = "force_fresh"
        expanded["synthesis_max_variants"] = widened_variants
        expanded["recipe_budget_controls"] = controls
        expanded["generator_expansion"] = expansion
        expanded["guidance"] = f"{expanded.get('guidance', '')} Stall recovery: widen generator recipes/parents before stopping.".strip()
        return expanded

    def _alpha_autoresearch_bool(self, payload: Dict[str, Any], key: str, default: bool) -> bool:
        value = payload.get(key)
        return default if value is None else bool(value)

    def _alpha_autoresearch_should_run_algorithm_experiments(
        self,
        session: SessionState,
        payload: Dict[str, Any],
    ) -> bool:
        explicit_controls = any(
            payload.get(key) not in (None, [], "")
            for key in (
                "base_candidate_path",
                "algorithm_experiment_variant_labels",
                "algorithm_experiment_rounds",
                "algorithm_experiment_max_experiments",
                "algorithm_experiment_fixed_time_budget_seconds",
                "algorithm_experiment_total_runtime_seconds",
                "algorithm_experiment_timeout_seconds",
                "agent_recipes",
                "research_program",
            )
        )
        default = bool(explicit_controls)
        return self._alpha_autoresearch_bool(payload, "run_algorithm_experiments", default)

    def _alpha_autoresearch_algorithm_experiment_payload(
        self,
        session: SessionState,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        experiment_payload: Dict[str, Any] = {
            "session_id": session.session_id,
            "base_candidate_path": payload.get("base_candidate_path") or str(ROOT / "algorithm.py"),
            "max_experiments": int(payload.get("algorithm_experiment_max_experiments") or 4),
            "max_total_runtime_seconds": float(payload.get("algorithm_experiment_total_runtime_seconds") or 180.0),
            "per_experiment_timeout_seconds": float(payload.get("algorithm_experiment_timeout_seconds") or 60.0),
            "timestamp_max": payload.get("timestamp_max")
            or (ROUND5_FULL_HORIZON_TIMESTAMP if self._dataset_scope_round(session) == "ROUND_5" else ROUND4_OFFICIAL_HORIZON_TIMESTAMP),
            "queue_share": float(payload.get("algorithm_experiment_queue_share") or 0.25),
            "market_trade_lag": int(payload.get("market_trade_lag") or 1),
            "deep_pair_proxy_fills": payload.get("deep_pair_proxy_fills"),
            "trader_data_internal_safety_threshold": payload.get("trader_data_internal_safety_threshold"),
            "include_baseline": True,
        }
        if payload.get("algorithm_experiment_fixed_time_budget_seconds") is not None:
            experiment_payload["fixed_time_budget_seconds"] = float(payload["algorithm_experiment_fixed_time_budget_seconds"])
            if payload.get("algorithm_experiment_total_runtime_seconds") is None:
                experiment_payload["max_total_runtime_seconds"] = float(payload["algorithm_experiment_fixed_time_budget_seconds"])
            if payload.get("algorithm_experiment_timeout_seconds") is None:
                experiment_payload["per_experiment_timeout_seconds"] = float(payload["algorithm_experiment_fixed_time_budget_seconds"])
        if payload.get("agent_recipes"):
            experiment_payload["agent_recipes"] = list(payload.get("agent_recipes") or [])
        if payload.get("research_program"):
            experiment_payload["research_program"] = str(payload.get("research_program") or "")
        if payload.get("deep_pair_proxy_fills"):
            experiment_payload["requested_deep_pair_proxy_fills"] = bool(payload.get("deep_pair_proxy_fills"))
        experiment_payload["deep_pair_proxy_fills"] = False
        if payload.get("algorithm_experiment_rounds"):
            experiment_payload["rounds"] = list(payload.get("algorithm_experiment_rounds") or [])
        if payload.get("algorithm_experiment_variant_labels"):
            experiment_payload["variant_labels"] = list(payload.get("algorithm_experiment_variant_labels") or [])
        return experiment_payload

    def _alpha_continuous_budget_has_validation_slice(
        self,
        payload: Dict[str, Any],
        *,
        deadline: Optional[float],
    ) -> bool:
        if not bool(payload.get("continuous_agent_autoresearch", False)) or deadline is None:
            return False
        min_slice_seconds = float(
            payload.get("algorithm_experiment_timeout_seconds")
            or payload.get("algorithm_experiment_fixed_time_budget_seconds")
            or 60.0
        )
        return max(0.0, deadline - time.monotonic()) >= min_slice_seconds

    def _alpha_autoresearch_replay_candidate_labels(self, session_id: str) -> List[str]:
        session = self.store.load(session_id)
        loaded_registry = load_candidate_registry()
        loaded_registry.update(self.candidate_registry)
        self.candidate_registry = loaded_registry
        latest_labels = [
            candidate_label
            for candidate_label in self._latest_synthesized_batch_labels(session, include_all=True)
            if candidate_label in self.candidate_registry
        ]
        if latest_labels:
            return latest_labels
        best = self._alpha_autoresearch_frontier_state(session).get("best_candidate") or {}
        label = str(best.get("label") or "")
        spec = self.candidate_registry.get(label)
        if spec is not None:
            return [label]
        return []

    def _replay_sweep_fingerprint(self, replay_kind: str, labels: List[str], payload: Dict[str, Any]) -> str:
        loaded_registry = load_candidate_registry()
        loaded_registry.update(self.candidate_registry)
        self.candidate_registry = loaded_registry
        code_hashes: Dict[str, Optional[str]] = {}
        for label in self._dedupe([str(item) for item in labels if item]):
            spec = self.candidate_registry.get(label)
            if spec is None:
                code_hashes[label] = None
                continue
            path = Path(str(spec.path))
            if not path.is_absolute():
                path = ROOT / path
            try:
                resolved = path.resolve()
            except OSError:
                code_hashes[label] = str(path)
                continue
            if resolved.exists() and resolved.is_file():
                code_hashes[label] = sha256_file(resolved)
            else:
                code_hashes[label] = str(resolved)
        identity = {
            "replay_kind": replay_kind,
            "candidate_labels": self._dedupe([str(item) for item in labels if item]),
            "candidate_code_hashes": code_hashes,
            "queue_shares": list(payload.get("queue_shares") or []),
            "include_taker": bool(payload.get("include_taker", True)),
            "include_day2_q25": bool(payload.get("include_day2_q25", False)),
            "include_day3_q25": bool(payload.get("include_day3_q25", False)),
            "include_day4_q25": bool(payload.get("include_day4_q25", False)),
            "timestamp_max": payload.get("timestamp_max"),
            "market_trade_lag": payload.get("market_trade_lag"),
            "deep_pair_proxy_fills": bool(payload.get("deep_pair_proxy_fills", False)),
            "trader_data_internal_safety_threshold": payload.get("trader_data_internal_safety_threshold"),
            "days": list(payload.get("days") or []),
        }
        return sha256_text(stable_json(identity))

    def _replay_fingerprint_changed(self, session: SessionState, snapshot_key: str, replay_fingerprint: str) -> bool:
        previous = session.evidence_snapshots.get(snapshot_key, {})
        if not isinstance(previous, dict) or not previous:
            return True
        return str(previous.get("replay_fingerprint") or "") != str(replay_fingerprint or "")

    def _alpha_autoresearch_frontier_state(self, session: SessionState) -> Dict[str, Any]:
        candidates = [
            self._alpha_autoresearch_candidate_score(candidate)
            for candidate in session.candidate_frontier
            if self._candidate_record_in_session_scope(session, candidate)
        ]
        round3_candidate = self._alpha_autoresearch_round3_score(session)
        if round3_candidate is not None:
            candidates.append(round3_candidate)
        round4_candidate = self._alpha_autoresearch_round4_score(session)
        if round4_candidate is not None:
            candidates.append(round4_candidate)
        algorithm_candidate = self._alpha_autoresearch_algorithm_experiment_score(session)
        if algorithm_candidate is not None:
            candidates.append(algorithm_candidate)
        candidates.sort(key=lambda item: (float(item.get("robust_score", 0.0)), str(item.get("label") or "")), reverse=True)
        latest_generated_labels = self._latest_synthesized_batch_labels(session, include_all=True)
        latest_generated_identity = self._alpha_generated_batch_identity(session, latest_generated_labels)
        replay_fingerprints = []
        for snapshot_key in ("round3_replay_candidates", "round4_replay_candidates", "round5_replay_candidates"):
            snapshot = session.evidence_snapshots.get(snapshot_key, {})
            if isinstance(snapshot, dict) and snapshot.get("replay_fingerprint"):
                replay_fingerprints.append(str(snapshot.get("replay_fingerprint")))
        return {
            "candidate_count": len(candidates),
            "best_candidate": candidates[0] if candidates else None,
            "top_candidates": candidates[:5],
            "generated_batch_count": len(session.generated_batches),
            "latest_generated_labels": latest_generated_labels,
            "latest_generated_label_count": len(latest_generated_labels),
            "latest_generated_semantic_fingerprints": latest_generated_identity["semantic_fingerprints"],
            "latest_generated_clone_cluster_ids": latest_generated_identity["clone_cluster_ids"],
            "latest_generated_product_families": latest_generated_identity["product_families"],
            "latest_generated_families": latest_generated_identity["families"],
            "latest_generated_recipes": latest_generated_identity["recipes"],
            "latest_generated_identity_by_label": latest_generated_identity["identity_by_label"],
            "experiment_count": len(session.experiments),
            "replay_fingerprints": replay_fingerprints,
            "next_action": session.next_action,
        }

    def _alpha_generated_batch_identity(
        self,
        session: SessionState,
        labels: List[str],
    ) -> Dict[str, Any]:
        latest_batch = self._latest_synthesized_batch(session)
        proposal_metadata: Dict[str, Dict[str, Any]] = {}
        for proposal in latest_batch.get("proposals", []):
            if isinstance(proposal, dict) and proposal.get("label"):
                proposal_metadata[str(proposal["label"])] = proposal
        semantic_fingerprints: List[str] = []
        clone_cluster_ids: List[str] = []
        product_families: List[str] = []
        families: List[str] = []
        recipes: List[str] = []
        identity_by_label: Dict[str, Dict[str, str]] = {}
        for label in labels:
            metadata = proposal_metadata.get(label, {})
            spec = self.candidate_registry.get(label)
            if spec is not None:
                path = Path(str(spec.path))
                if path.exists() and path.is_file():
                    metadata = {**metadata, **candidate_metadata_for_path(path)}
            semantic = str(metadata.get("semantic_fingerprint") or "")
            clone = str(metadata.get("clone_cluster_id") or "")
            product_family = str(metadata.get("product_family") or (spec.product_family if spec is not None else "") or "")
            family = str(metadata.get("family") or product_family or "")
            recipe = str(metadata.get("recipe") or "")
            semantic_fingerprints.append(semantic or f"label:{label}")
            clone_cluster_ids.append(clone or semantic or f"label:{label}")
            if product_family:
                product_families.append(product_family)
            if family:
                families.append(family)
            if recipe:
                recipes.append(recipe)
            identity_by_label[label] = {
                "semantic_fingerprint": semantic or f"label:{label}",
                "clone_cluster_id": clone or semantic or f"label:{label}",
                "product_family": product_family,
                "family": family,
                "recipe": recipe,
            }
        return {
            "semantic_fingerprints": self._dedupe(semantic_fingerprints),
            "clone_cluster_ids": self._dedupe(clone_cluster_ids),
            "product_families": self._dedupe(product_families),
            "families": self._dedupe(families),
            "recipes": self._dedupe(recipes),
            "identity_by_label": identity_by_label,
        }

    def _alpha_semantic_coverage_summary(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "semantic_fingerprints": list(state.get("latest_generated_semantic_fingerprints", [])),
            "clone_cluster_ids": list(state.get("latest_generated_clone_cluster_ids", [])),
            "product_families": list(state.get("latest_generated_product_families", [])),
            "families": list(state.get("latest_generated_families", [])),
            "recipes": list(state.get("latest_generated_recipes", [])),
        }

    def _alpha_semantic_progress_changed(self, before_state: Dict[str, Any], after_state: Dict[str, Any]) -> bool:
        return self._alpha_semantic_coverage_summary(before_state) != self._alpha_semantic_coverage_summary(after_state)

    def _alpha_autoresearch_frontier_signature(self, state: Dict[str, Any]) -> str:
        top = []
        latest_identity_by_label = (
            state.get("latest_generated_identity_by_label", {})
            if isinstance(state.get("latest_generated_identity_by_label"), dict)
            else {}
        )
        for candidate in list(state.get("top_candidates", []))[:5]:
            if not isinstance(candidate, dict):
                continue
            label = str(candidate.get("label") or "")
            candidate_identity = latest_identity_by_label.get(label, {})
            candidate_semantic = (
                candidate_identity.get("semantic_fingerprint")
                if isinstance(candidate_identity, dict)
                else ""
            ) or str(candidate.get("semantic_fingerprint") or label)
            candidate_clone = (
                candidate_identity.get("clone_cluster_id")
                if isinstance(candidate_identity, dict)
                else ""
            ) or str(candidate.get("clone_cluster_id") or candidate_semantic)
            top.append(
                {
                    "identity": candidate_semantic,
                    "clone_cluster_id": candidate_clone,
                    "kind": candidate.get("kind"),
                    "robust_score": candidate.get("robust_score"),
                    "robust_pass": candidate.get("robust_pass"),
                    "promotion_decision": candidate.get("promotion_decision"),
                    "round_aware_verdict": candidate.get("round_aware_verdict"),
                }
            )
        return sha256_text(
            stable_json(
                {
                    "candidate_count": state.get("candidate_count"),
                    "latest_generated_semantic_fingerprints": state.get("latest_generated_semantic_fingerprints", []),
                    "latest_generated_clone_cluster_ids": state.get("latest_generated_clone_cluster_ids", []),
                    "latest_generated_product_families": state.get("latest_generated_product_families", []),
                    "latest_generated_families": state.get("latest_generated_families", []),
                    "latest_generated_recipes": state.get("latest_generated_recipes", []),
                    "replay_fingerprints": state.get("replay_fingerprints", []),
                    "top_candidates": top,
                    "next_action": state.get("next_action"),
                }
            )
        )

    def _alpha_autoresearch_candidate_score(self, candidate: CandidateRecord) -> Dict[str, Any]:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        promotion = metadata.get("promotion", {}) if isinstance(metadata.get("promotion"), dict) else {}
        decision = str(promotion.get("decision") or "none")
        rank = {
            "promote": 4,
            "wait_official": 3,
            "review": 2,
            "hold": 1,
            "reject": -2,
            "baseline_reference": 0,
            "none": 0,
        }.get(decision, 0)
        score = float(rank) * 1000.0
        reasons = [f"promotion_{decision}"]
        fresh = metadata.get("fresh_metrics", {}) if isinstance(metadata.get("fresh_metrics"), dict) else {}
        min_median = self._optional_float(fresh.get("min_median_total_pnl_delta"))
        min_q1 = self._optional_float(fresh.get("min_q1_total_pnl_delta"))
        drawdown = self._optional_float(fresh.get("worst_median_max_drawdown_delta"))
        if min_median is not None:
            score += max(-300.0, min(300.0, min_median))
            reasons.append("fresh_median_margin")
        if min_q1 is not None:
            score += max(-250.0, min(250.0, min_q1 * 0.75))
            reasons.append("fresh_q1_margin")
        if drawdown is not None and drawdown > 0.0:
            score -= min(400.0, drawdown * 2.0)
            reasons.append("drawdown_penalty")
        round_aware = metadata.get("round_aware") if isinstance(metadata.get("round_aware"), dict) else {}
        if not round_aware and isinstance(metadata.get("shared_round_aware"), dict):
            round_aware = metadata.get("shared_round_aware", {})
        verdict = str(round_aware.get("verdict") or "missing")
        verdict_bonus = {
            "portable_upgrade": 220.0,
            "self_check_pass": 160.0,
            "round2_specialist": 30.0,
            "indistinguishable_local": -60.0,
            "reject_local": -350.0,
            "missing": -120.0,
        }.get(verdict, 0.0)
        score += verdict_bonus
        reasons.append(f"round_aware_{verdict}")
        holdout_required = bool(metadata.get("holdout_required"))
        holdout = metadata.get("holdout_round_aware", {}) if isinstance(metadata.get("holdout_round_aware"), dict) else {}
        if holdout_required:
            if bool(holdout.get("holdout_pass")):
                score += 180.0
                reasons.append("holdout_pass")
            else:
                score -= 500.0
                reasons.append("holdout_missing_or_failed")
        history = metadata.get("history", {}) if isinstance(metadata.get("history"), dict) else {}
        score += float(int(history.get("official_positive_count", 0) or 0)) * 160.0
        score -= float(int(history.get("official_negative_count", 0) or 0)) * 260.0
        score -= float(int(history.get("round_reject_count", 0) or 0)) * 80.0
        trust_vetoes = metadata.get("trust_vetoes", []) if isinstance(metadata.get("trust_vetoes"), list) else []
        for veto in trust_vetoes:
            code = str(veto.get("code") if isinstance(veto, dict) else veto)
            score -= 260.0 if code in {"fresh_margin_fail", "catastrophic_lane_fail", "catastrophic_drawdown_lane"} else 90.0
            reasons.append(f"veto_{code}")
        quarantine = metadata.get("quarantine", {}) if isinstance(metadata.get("quarantine"), dict) else {}
        if quarantine.get("blocked"):
            score -= 500.0
            reasons.append("quarantine_blocked")
        score += float(candidate.confidence or 0.0) * 25.0
        robust_pass = (
            decision in {"promote", "wait_official", "review", "hold"}
            and verdict in {"portable_upgrade", "self_check_pass", "round2_specialist"}
            and (not holdout_required or bool(holdout.get("holdout_pass")))
            and not trust_vetoes
        )
        return {
            "candidate_id": candidate.candidate_id,
            "label": candidate.label,
            "kind": candidate.kind,
            "product_family": metadata.get("product_family"),
            "robust_score": round(score, 3),
            "promotion_decision": decision,
            "round_aware_verdict": verdict,
            "holdout_required": holdout_required,
            "holdout_pass": (not holdout_required) or bool(holdout.get("holdout_pass")),
            "estimated_edge": candidate.estimated_edge,
            "confidence": candidate.confidence,
            "robust_pass": robust_pass,
            "score_reasons": self._dedupe(reasons),
        }

    def _alpha_autoresearch_round3_score(self, session: SessionState) -> Optional[Dict[str, Any]]:
        if self._dataset_scope_round(session) != "ROUND_3":
            return None
        latest_batch = self._latest_synthesized_batch(session)
        labels = [str(label) for label in latest_batch.get("candidate_labels", []) if label]
        replay = session.evidence_snapshots.get("round3_replay_batch", {})
        if not labels and not replay:
            return None
        gate = replay.get("gate", {}) if isinstance(replay, dict) else {}
        score = 0.0
        reasons = []
        if gate.get("pass"):
            score += 1300.0
            reasons.append("round3_replay_pass")
        elif gate.get("hard_safety_pass"):
            score += 650.0
            reasons.append("round3_hard_safety_pass")
        elif gate:
            score -= 300.0
            reasons.append("round3_replay_fail")
        if gate.get("calibrated_pass"):
            score += 350.0
            reasons.append("official_fill_calibrated_pass")
        calibrated = gate.get("calibrated_fill_posterior", {}) if isinstance(gate, dict) else {}
        if isinstance(calibrated, dict):
            score += max(-250.0, min(250.0, float(calibrated.get("calibrated_expected_pnl", 0.0) or 0.0)))
        return {
            "candidate_id": "",
            "label": str(replay.get("candidate_label") or (labels[0] if labels else Path(str(replay.get("candidate_path", "algorithm.py"))).stem)),
            "kind": "round3_replay_candidate",
            "product_family": "round3",
            "robust_score": round(score, 3),
            "promotion_decision": "round3_replay_gate",
            "round_aware_verdict": "round3_replay_only",
            "holdout_required": False,
            "holdout_pass": bool(gate.get("pass") or gate.get("hard_safety_pass")),
            "estimated_edge": calibrated.get("calibrated_expected_pnl") if isinstance(calibrated, dict) else None,
            "confidence": 0.5 if gate else 0.1,
            "robust_pass": bool(gate.get("pass")),
            "score_reasons": reasons or ["round3_synthesized_waiting_for_replay"],
        }

    def _alpha_autoresearch_round4_score(self, session: SessionState) -> Optional[Dict[str, Any]]:
        if self._dataset_scope_round(session) != "ROUND_4":
            return None
        latest_batch = self._latest_synthesized_batch(session)
        labels = [str(label) for label in latest_batch.get("candidate_labels", []) if label]
        replay = session.evidence_snapshots.get("round4_replay_batch", {})
        if not labels and not replay:
            return None
        gate = replay.get("gate", {}) if isinstance(replay, dict) else {}
        score = 0.0
        reasons: List[str] = []
        if gate.get("pass"):
            score += 1500.0
            reasons.append("round4_counterparty_replay_pass")
        elif gate.get("hard_safety_pass"):
            score += 750.0
            reasons.append("round4_counterparty_safety_pass")
        elif gate:
            score -= 350.0
            reasons.append("round4_counterparty_replay_fail")
        if gate.get("checks", {}).get("counterparty_tags_present"):
            score += 120.0
            reasons.append("counterparty_tags_present")
        if gate.get("checks", {}).get("market_trades_lagged"):
            score += 120.0
            reasons.append("lagged_market_trades")
        risk = gate.get("risk_adjusted", {}) if isinstance(gate, dict) else {}
        q25 = risk.get("q25", {}) if isinstance(risk, dict) else {}
        if q25:
            score += max(-300.0, min(300.0, float(q25.get("final_total_pnl", 0.0) or 0.0)))
            score -= min(250.0, max(0.0, float(q25.get("max_day_drawdown", 0.0) or 0.0) - 60.0))
        return {
            "candidate_id": "",
            "label": str(replay.get("candidate_label") or (labels[0] if labels else Path(str(replay.get("candidate_path", "algorithm.py"))).stem)),
            "kind": "round4_counterparty_replay_candidate",
            "product_family": "round4",
            "robust_score": round(score, 3),
            "promotion_decision": "round4_counterparty_replay_gate",
            "round_aware_verdict": "round4_counterparty_replay_only",
            "holdout_required": True,
            "holdout_pass": bool(gate.get("pass") or gate.get("hard_safety_pass")),
            "estimated_edge": q25.get("final_total_pnl") if q25 else None,
            "confidence": 0.55 if gate else 0.1,
            "robust_pass": bool(gate.get("pass")),
            "score_reasons": reasons or ["round4_synthesized_waiting_for_counterparty_replay"],
        }

    def _alpha_autoresearch_algorithm_experiment_score(self, session: SessionState) -> Optional[Dict[str, Any]]:
        snapshot = session.evidence_snapshots.get("algorithm_autoresearch_experiments", {})
        if not isinstance(snapshot, dict) or not snapshot:
            return None
        best = snapshot.get("best_variant", {}) if isinstance(snapshot.get("best_variant"), dict) else {}
        if not best:
            return None
        score = float(best.get("robust_score", 0.0) or 0.0)
        improvement = float(best.get("improvement_vs_baseline", 0.0) or 0.0)
        reasons = ["algorithm_experiment_best"]
        if improvement > 0.0:
            reasons.append("baseline_improved")
        if bool(best.get("holdout_pass")):
            reasons.append("holdout_pass")
        return {
            "candidate_id": "",
            "label": str(best.get("label") or "algorithm_experiment"),
            "kind": "algorithm_autoresearch_experiment",
            "product_family": "round4" if self._is_round4_session(session) else "round3",
            "robust_score": round(score, 3),
            "promotion_decision": "algorithm_experiment_replay_gate",
            "round_aware_verdict": "bounded_round3_round4_replay",
            "holdout_required": True,
            "holdout_pass": bool(best.get("holdout_pass")),
            "estimated_edge": best.get("primary_final_total_pnl"),
            "confidence": 0.65 if bool(best.get("holdout_pass")) and improvement > 0.0 else 0.35,
            "robust_pass": bool(best.get("holdout_pass")) and improvement > 0.0,
            "score_reasons": reasons,
            "candidate_path": best.get("candidate_path"),
        }

    def _alpha_autoresearch_iteration_decision(
        self,
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
        *,
        best_score: float,
        min_score_delta: float,
        crashed: bool,
    ) -> Dict[str, Any]:
        if crashed:
            return {"status": "crash", "reason": "iteration_error", "best_candidate": before_state.get("best_candidate")}
        candidate = after_state.get("best_candidate")
        if not candidate:
            return {"status": "discard", "reason": "no_candidate_after_iteration", "best_candidate": None}
        after_score = float(candidate.get("robust_score", float("-inf")))
        threshold = best_score + min_score_delta
        if after_score > threshold:
            return {"status": "keep", "reason": "robust_score_improved", "best_candidate": candidate}
        before_candidate = before_state.get("best_candidate") or {}
        before_score = float(before_candidate.get("robust_score", float("-inf"))) if before_candidate else float("-inf")
        if after_score > before_score:
            return {"status": "neutral", "reason": "improved_iteration_but_not_best_so_far", "best_candidate": candidate}
        return {"status": "discard", "reason": "no_robust_frontier_advance", "best_candidate": candidate}

    def _continue_session_inline(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        operation: Dict[str, Any],
    ) -> Dict[str, Any]:
        guidance = payload.get("guidance")
        if guidance:
            session.guidance_log.append(str(guidance))
        official_ingest_summary = self._ingest_official_result_records(
            session,
            list(payload.get("official_result_records") or []),
        )
        if self._is_round3_session(session):
            return self._continue_round3_session_inline(session, payload, operation, official_ingest_summary)
        if self._is_round4_session(session):
            return self._continue_round4_session_inline(session, payload, operation, official_ingest_summary)
        if self._is_round5_session(session):
            return self._continue_round5_session_inline(session, payload, operation, official_ingest_summary)

        max_steps = max(1, int(payload.get("max_steps", 1)))
        approval_mode = payload.get("approval_mode", "pause_before_patch_plan")
        refresh_mode = self._resolve_refresh_mode(session, payload)
        frontier_changed = False
        new_top_candidate_ids: List[str] = []
        summaries: List[str] = []
        empty_generated_labels = False
        generated_label_count = 0
        if official_ingest_summary:
            summaries.append(official_ingest_summary)

        guidance_refresh = self._guidance_requests_refresh(guidance)
        for step_index in range(max_steps):
            refresh_requested = refresh_mode == "force_fresh" or guidance_refresh
            used_shared = False
            artifact: Optional[Dict[str, Any]] = None
            idea_library_ran_fresh = False
            round_aware_ran_fresh = False
            round_aware_artifact: Optional[Dict[str, Any]] = None
            fresh_candidate_labels: List[str] = []
            idea_result: Optional[Dict[str, Any]] = None
            round_aware_result: Optional[Dict[str, Any]] = None
            evaluate_latest_synthesized_only = self._evaluate_latest_synthesized_only(session, payload)
            if evaluate_latest_synthesized_only:
                if not self._latest_synthesized_batch_labels(session, include_all=True) or payload.get("auto_synthesize"):
                    synth_summary = self._maybe_auto_synthesize(session, payload)
                    if synth_summary:
                        summaries.append(synth_summary)
                fresh_candidate_labels = self._latest_synthesized_batch_labels(session, include_all=True)
                generated_label_count = len(fresh_candidate_labels)
                auto_synthesis = session.evidence_snapshots.get("auto_synthesis", {})
                if (
                    not fresh_candidate_labels
                    and isinstance(auto_synthesis, dict)
                    and int(auto_synthesis.get("variant_count", -1) or 0) == 0
                ):
                    empty_generated_labels = True
                source_summary = "Prepared latest synthesized-only batch for bulk shortlist screening."
                artifact_paths = {}
                fingerprint = ""
                if not fresh_candidate_labels:
                    summaries.append("No latest synthesized labels available for evaluate_latest_synthesized_only.")
            elif not refresh_requested and self._latest_synthesized_batch_labels(session):
                fresh_candidate_labels = self._latest_synthesized_batch_labels(session)
                source_summary = "Prepared fresh synthesized batch for bulk shortlist screening."
                artifact_paths: Dict[str, str] = {}
                fingerprint = ""
            elif (
                not refresh_requested
                and not session.candidate_frontier
                and self.shared_idea_library_path.exists()
                and refresh_mode != "force_fresh"
                and self._can_use_shared_idea_artifact(session)
            ):
                artifact = normalize_idea_library_artifact(json.loads(self.shared_idea_library_path.read_text()))
                source_summary = "Hydrated frontier from shared bootstrap idea-library artifact."
                used_shared = True
                artifact_paths = {"idea_library_summary": str(self.shared_idea_library_path)}
                command = ["hydrate_shared_artifact", str(self.shared_idea_library_path)]
                fingerprint = self.store.compute_experiment_fingerprint(
                    self.shared_idea_library_path,
                    {"mode": "shared_artifact_import"},
                    session.dataset_scope,
                )
            else:
                synth_summary = self._maybe_auto_synthesize(session, payload)
                if synth_summary:
                    summaries.append(synth_summary)
                auto_synthesis = session.evidence_snapshots.get("auto_synthesis", {})
                if isinstance(auto_synthesis, dict) and int(auto_synthesis.get("variant_count", -1) or 0) == 0:
                    empty_generated_labels = True
                if session.candidate_frontier and not refresh_requested:
                    summaries.append("Frontier already hydrated. Generating next fresh candidate batch.")
                generated_batch = self._generate_candidate_batch_internal(
                    session,
                    batch_size=int(payload.get("candidate_batch_size", session.max_candidates_per_batch)),
                    include_rejected=bool(payload.get("include_rejected_candidates", False)),
                    focus_family=payload.get("focus_family"),
                    exclude_labels=self._requested_exclude_labels(session, payload),
                    include_historical_controls=self._include_historical_controls(session, payload),
                    persist=True,
                    allow_quarantined=bool(payload.get("allow_quarantined", False)),
                )
                fresh_candidate_labels = [str(label) for label in generated_batch.get("candidate_labels", []) if label]
                generated_label_count = len(fresh_candidate_labels)
                if not fresh_candidate_labels:
                    empty_generated_labels = True
                source_summary = "Prepared fresh generated batch for bulk shortlist screening."
                artifact_paths = {}
                fingerprint = ""

            if fresh_candidate_labels:
                candidate_preflight = self._candidate_preflight_filter_labels(
                    session,
                    fresh_candidate_labels,
                    source_context=source_summary,
                )
                fresh_candidate_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
                blocked_count = int(candidate_preflight.get("blocked_candidate_count", 0) or 0)
                if blocked_count:
                    summaries.append(f"Candidate preflight blocked {blocked_count} failed labels before evaluation.")
                if not fresh_candidate_labels:
                    summaries.append("Candidate preflight left no eligible labels for evaluation.")
                    continue
                candidate_composition = self._candidate_selection_composition(session, fresh_candidate_labels)
                budget_plan = self._evaluation_budget_plan(
                    session,
                    fresh_candidate_labels,
                    run_round_aware=self._should_run_round_aware(session, payload, bool(fresh_candidate_labels)),
                    run_idea_library=session.session_role != "generator",
                )
                session.evidence_snapshots["candidate_selection_plan"] = {
                    "session_id": session.session_id,
                    "source_summary": source_summary,
                    "evaluate_latest_synthesized_only": evaluate_latest_synthesized_only,
                    "candidate_labels": list(fresh_candidate_labels),
                    "candidate_count": len(fresh_candidate_labels),
                    "candidate_preflight": candidate_preflight,
                    "candidate_composition": candidate_composition,
                    "budget_plan": budget_plan,
                    "generated_at": utc_now_iso(),
                }
                self._checkpoint_operation(
                    session,
                    operation,
                    phase="candidate_selection",
                    summary=(
                        f"Selected {len(fresh_candidate_labels)} candidates; "
                        f"{candidate_composition.get('latest_synthesized_count', 0)} latest-synthesized, "
                        f"{candidate_composition.get('previously_tested_count', 0)} previously tested. "
                        f"Budget estimate: {budget_plan.get('expected_completed_report_count', 0)} completed reports."
                    ),
                    step_index=step_index + 1,
                    extra={
                        "candidate_selection_plan": session.evidence_snapshots["candidate_selection_plan"],
                    },
                )
                preflight_checks = []
                if self._should_run_round_aware(session, payload, bool(fresh_candidate_labels)):
                    preflight_checks.append(
                        self._cache_preflight_check(
                            session,
                            "round_aware",
                            self._round_aware_cache_descriptor(session, fresh_candidate_labels),
                        )
                    )
                if session.session_role != "generator":
                    preflight_checks.append(
                        self._cache_preflight_check(
                            session,
                            "idea_library",
                            self._idea_library_cache_descriptor(session, fresh_candidate_labels),
                        )
                    )
                session.evidence_snapshots["eval_cache_preflight"] = {
                    "session_id": session.session_id,
                    "candidate_labels": list(fresh_candidate_labels),
                    "candidate_count": len(fresh_candidate_labels),
                    "candidate_composition": candidate_composition,
                    "budget_plan": budget_plan,
                    "cache_policy": self._cache_policy(session),
                    "hit_count": sum(1 for item in preflight_checks if item.get("would_hit")),
                    "miss_count": sum(1 for item in preflight_checks if item.get("would_miss")),
                    "checks": preflight_checks,
                    "generated_at": utc_now_iso(),
                }
                preflight_snapshot = session.evidence_snapshots["eval_cache_preflight"]
                preflight_diff = self._cache_preflight_diff(preflight_snapshot)
                self._checkpoint_operation(
                    session,
                    operation,
                    phase="eval_cache_preflight",
                    summary=(
                        f"Eval-cache preflight: {preflight_snapshot['hit_count']} would-hit, "
                        f"{preflight_snapshot['miss_count']} would-miss."
                    ),
                    step_index=step_index + 1,
                    extra={
                        "eval_cache_preflight": preflight_snapshot,
                        "preflight_diff": preflight_diff,
                    },
                )
                if self._should_run_round_aware(session, payload, bool(fresh_candidate_labels)):
                    round_aware_result = self._run_round_aware_batch(
                        session,
                        fresh_candidate_labels,
                        source_context="fresh_bulk_shortlist",
                    )
                    round_aware_ran_fresh = True
                    round_aware_artifact = round_aware_result["artifact"]
                    summaries.append(round_aware_result["summary"])
                    self._checkpoint_operation(
                        session,
                        operation,
                        phase="round_aware",
                        summary=round_aware_result["summary"],
                        step_index=step_index + 1,
                    )
                    shortlist_limit = max(
                        1,
                        min(
                            session.max_candidates_per_batch,
                            max(2, (len(fresh_candidate_labels) + 1) // 2),
                        ),
                    )
                    shortlisted_labels = self._shortlist_labels_from_round_aware(
                        round_aware_result["artifact"],
                        candidate_labels=fresh_candidate_labels,
                        limit=shortlist_limit,
                    )
                    session.evidence_snapshots["shortlist_lane"] = {
                        "source_candidates": list(fresh_candidate_labels),
                        "shortlisted_candidates": list(shortlisted_labels),
                        "source_context": "fresh_bulk_shortlist",
                        "candidate_count": len(fresh_candidate_labels),
                        "shortlist_count": len(shortlisted_labels),
                        "artifact_paths": {"round_aware_lane_approval": str(round_aware_result["artifact_path"])},
                    }
                else:
                    shortlisted_labels = fresh_candidate_labels[: session.max_candidates_per_batch]
                if shortlisted_labels and session.session_role != "generator":
                    idea_result = self._run_idea_library_refresh(
                        session,
                        shortlisted_labels,
                        source_context="bulk-shortlist survivors",
                    )
                    artifact = idea_result["artifact"]
                    source_summary = idea_result["source_summary"]
                    artifact_paths = idea_result["artifact_paths"]
                    fingerprint = idea_result["fingerprint"]
                    command = idea_result["command"]
                    idea_library_ran_fresh = True
                elif shortlisted_labels:
                    summaries.append(
                        f"Generator session selected {len(shortlisted_labels)} labels and skipped idea-library evaluation."
                    )
                    self._checkpoint_operation(
                        session,
                        operation,
                        phase="idea_library",
                        summary=summaries[-1],
                        step_index=step_index + 1,
                    )
                else:
                    summaries.append("Bulk shortlist found no survivors for expensive idea-library evaluation.")
                    self._checkpoint_operation(
                        session,
                        operation,
                        phase="idea_library",
                        summary=summaries[-1],
                        step_index=step_index + 1,
                    )

            if artifact is not None:
                validation_baseline = (
                    idea_result.get("validation_baseline")
                    if isinstance(idea_result, dict)
                    else self._validation_baseline_for_paths(artifact_paths)
                )
                cache_metadata = (
                    idea_result.get("cache_metadata")
                    if isinstance(idea_result, dict)
                    else {"status": "none", "cache_hit": False}
                )
                experiment = self._new_experiment_record(
                    session,
                    experiment_kind="idea_library_refresh",
                    fingerprint=fingerprint,
                    command=command,
                    script_path=str(self.shared_idea_library_path if used_shared else SCRIPTS / "run_idea_library.py"),
                    artifact_paths=artifact_paths,
                    summary=source_summary,
                    validation_baseline=validation_baseline,
                    cache_metadata=cache_metadata,
                )
                session.experiments.append(experiment)
                session.evidence_snapshots["idea_library"] = {
                    "artifact_paths": artifact_paths,
                    "best_candidate": artifact.get("best_candidate", {}).get("label") if artifact.get("best_candidate") else None,
                    "ranked_count": len(artifact.get("ranked_candidates", [])),
                    "source": "shared" if used_shared else "fresh",
                    "dataset_scope": dict(session.dataset_scope),
                    "cache_metadata": cache_metadata,
                }
                self._stamp_snapshot_artifacts(
                    session,
                    "idea_library",
                    artifact_paths,
                    artifact_type="idea_library",
                    source="shared_bootstrap" if used_shared else "fresh_evaluation",
                    validation_baseline=validation_baseline,
                )
                previous_ids = {candidate.candidate_id for candidate in session.candidate_frontier}
                session.candidate_frontier = self._extract_candidates(artifact, session.max_candidates_per_batch, session=session)
                round_snapshot = session.evidence_snapshots.get("round_aware", {})
                round_path = round_snapshot.get("artifact_paths", {}).get("round_aware_lane_approval")
                if round_aware_ran_fresh and round_path:
                    round_aware_artifact = normalize_round_aware_artifact(json.loads(Path(str(round_path)).read_text()))
                if round_aware_artifact is not None:
                    self._attach_round_aware_reports(session, round_aware_artifact)
                self._attach_motif_panel_reports(session)
                session.rejected_candidates = self._extract_rejected_candidates(artifact)
                self._record_idea_library_metrics(
                    session,
                    artifact,
                    artifact_path=artifact_paths["idea_library_summary"],
                    source="shared" if used_shared else "fresh",
                )
                current_ids = {candidate.candidate_id for candidate in session.candidate_frontier}
                changed_ids = sorted(current_ids - previous_ids)
                frontier_changed = frontier_changed or bool(changed_ids) or not previous_ids
                new_top_candidate_ids.extend(changed_ids)
                summaries.append(
                    f"{source_summary} Loaded {len(session.candidate_frontier)} candidates and {len(session.rejected_candidates)} rejected ideas."
                )
                self._checkpoint_operation(session, operation, phase="idea_library", summary=summaries[-1], step_index=step_index + 1)
            elif summaries:
                self._checkpoint_operation(session, operation, phase="idea_library", summary=summaries[-1], step_index=step_index + 1)

            round_aware_summary = None
            if not round_aware_ran_fresh:
                round_aware_summary = self._maybe_run_round_aware(
                    session,
                    payload,
                    refresh_requested or idea_library_ran_fresh,
                )
            if round_aware_summary:
                summaries.append(round_aware_summary)
                self._checkpoint_operation(session, operation, phase="round_aware", summary=round_aware_summary, step_index=step_index + 1)

            official_summary = self._maybe_run_official_batch(session, payload, refresh_requested)
            if official_summary:
                summaries.append(official_summary)
                self._checkpoint_operation(session, operation, phase="official_batch", summary=official_summary, step_index=step_index + 1)

            promotion_summary = self._apply_promotion_gate(session)
            if promotion_summary:
                summaries.append(promotion_summary)
                self._checkpoint_operation(session, operation, phase="promotion", summary=promotion_summary, step_index=step_index + 1)

            next_action = self._next_action_from_promotion(session)
            if approval_mode == "pause_before_patch_plan" and next_action in {"request_patch_plan", "record_official_batch"}:
                session.status = "awaiting_approval"
                session.next_action = next_action
                if next_action == "request_patch_plan":
                    summaries.append("Paused before patch planning because promotion gate found implementation-ready candidate.")
                else:
                    summaries.append("Paused for official evidence because top candidate still needs official confirmation.")
                break

        if not summaries:
            summaries.append("No session work performed.")

        session.last_summary = " ".join(summaries)
        if session.status != "awaiting_approval":
            session.status = "paused"
            session.next_action = self._next_action_from_promotion(session)
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)

        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "frontier_changed": frontier_changed,
            "empty_generated_labels": empty_generated_labels,
            "generated_label_count": generated_label_count,
            "new_top_candidate_ids": new_top_candidate_ids[: session.max_candidates_per_batch],
            "summary": session.last_summary,
            "next_action": session.next_action,
            "candidate_selection_plan": session.evidence_snapshots.get("candidate_selection_plan"),
            "eval_cache_preflight": session.evidence_snapshots.get("eval_cache_preflight"),
            "preflight_diff": self._cache_preflight_diff(session.evidence_snapshots.get("eval_cache_preflight", {})),
        }

    def _continue_round3_session_inline(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        operation: Dict[str, Any],
        official_ingest_summary: str,
    ) -> Dict[str, Any]:
        summaries: List[str] = []
        if official_ingest_summary:
            summaries.append(official_ingest_summary)
        context_payload: Dict[str, Any] = {"session_id": session.session_id, "latest": 5}
        if payload.get("official_logs_root"):
            context_payload["logs_root"] = payload.get("official_logs_root")
        context = self.get_round3_context(context_payload)
        official = self.score_round3_official_logs(context_payload)
        latest_run = official.get("latest_run_id")
        latest = next((run for run in official.get("runs", []) if run.get("run_id") == latest_run), {})
        graph = latest.get("graph", {}) if isinstance(latest, dict) else {}
        recommendations = context.get("recommendations", []) if isinstance(context, dict) else []
        summaries.append(
            "Round 3 context refreshed: "
            f"latest official {latest_run}, profit {float(latest.get('profit', 0.0)):.3f}, "
            f"maxDD {float(graph.get('max_drawdown', 0.0)):.3f}, "
            f"recommendations {len(recommendations)}."
        )
        self._checkpoint_operation(
            session,
            operation,
            phase="round3_context",
            summary=summaries[-1],
            step_index=1,
        )

        synth_summary = ""
        previous_batch_id = self._latest_synthesized_batch(session).get("batch_id")
        synth_attempted = False
        if self._round3_should_auto_synthesize(session, payload):
            synth_attempted = True
            synth_summary = self._maybe_auto_synthesize(session, payload)
            if synth_summary:
                summaries.append(synth_summary)
                self._checkpoint_operation(
                    session,
                    operation,
                    phase="round3_synthesis",
                    summary=synth_summary,
                    step_index=2,
                )

        latest_batch = self._latest_synthesized_batch(session)
        latest_batch_id = latest_batch.get("batch_id")
        fresh_synth_batch = (not synth_attempted) or latest_batch_id != previous_batch_id
        raw_latest_labels = [str(label) for label in latest_batch.get("candidate_labels", []) if label] if fresh_synth_batch else []
        latest_labels = self._latest_synthesized_batch_labels(session, include_all=True) if fresh_synth_batch else []
        candidate_preflight: Dict[str, Any] = {}
        if raw_latest_labels:
            candidate_preflight = self._candidate_preflight_filter_labels(
                session,
                raw_latest_labels,
                source_context="round3_synthesized_replay_screening",
            )
            latest_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
            if candidate_preflight.get("blocked_candidate_count"):
                summaries.append(
                    f"Candidate preflight blocked {candidate_preflight.get('blocked_candidate_count')} failed Round 3 labels."
                )
        if raw_latest_labels:
            candidate_composition = self._candidate_selection_composition(session, latest_labels)
            session.evidence_snapshots["candidate_selection_plan"] = {
                "session_id": session.session_id,
                "source_summary": "Prepared Round 3 synthesized candidates for replay screening.",
                "evaluate_latest_synthesized_only": True,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "input_candidate_labels": list(raw_latest_labels),
                "input_candidate_count": len(raw_latest_labels),
                "candidate_preflight": candidate_preflight,
                "candidate_composition": candidate_composition,
                "budget_plan": {
                    "planner_kind": "round3_replay_only",
                    "legacy_idea_library_enabled": False,
                    "legacy_round_aware_enabled": False,
                    "expected_completed_report_count": 0,
                    "recommended_next_gate": "run_round3_replay_batch",
                },
                "generated_at": utc_now_iso(),
            }
            session.evidence_snapshots["eval_cache_preflight"] = {
                "session_id": session.session_id,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "candidate_composition": candidate_composition,
                "budget_plan": session.evidence_snapshots["candidate_selection_plan"]["budget_plan"],
                "cache_policy": self._cache_policy(session),
                "hit_count": 0,
                "miss_count": 0,
                "checks": [],
                "round3_replay_only": True,
                "generated_at": utc_now_iso(),
            }
            self.store.save(session)

        replay_summary = ""
        replay_label_set_changed = False
        replay_fingerprint = ""
        if bool(payload.get("run_round3_replay_batch")):
            if latest_labels:
                replay_payload = {
                    "session_id": session.session_id,
                    "_operation_id": operation.get("operation_id"),
                    "candidate_labels": latest_labels,
                    "queue_shares": payload.get("queue_shares") or [0.10, 0.25, 0.50],
                    "include_taker": True,
                    "include_day2_q25": True,
                    "timestamp_max": payload.get("timestamp_max") or ROUND3_OFFICIAL_HORIZON_TIMESTAMP,
                    "timeout_seconds": payload.get("timeout_seconds") or 45,
                    "response_mode": payload.get("response_mode") or "artifact_only",
                }
                replay_fingerprint = self._replay_sweep_fingerprint("round3", latest_labels, replay_payload)
                replay_label_set_changed = self._replay_fingerprint_changed(
                    session,
                    "round3_replay_candidates",
                    replay_fingerprint,
                )
                replay = self.run_round3_replay_batch(replay_payload)
                session = self.store.load(session.session_id)
                replay_summary = str(replay.get("summary") or "")
                if replay_summary:
                    summaries.append(replay_summary)
                    self._checkpoint_operation(
                        session,
                        operation,
                        phase="round3_replay",
                        summary=replay_summary,
                        step_index=3,
                    )
            else:
                replay_summary = "Round 3 replay skipped: no eligible synthesized labels; algorithm.py fallback disabled."
                summaries.append(replay_summary)
                self._checkpoint_operation(session, operation, phase="round3_replay_skipped", summary=replay_summary, step_index=3)

        session.last_summary = " ".join(summaries)
        session.status = "paused"
        session.next_action = "run_round3_replay_batch" if latest_labels and not replay_summary else "get_round3_context"
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "frontier_changed": replay_label_set_changed,
            "replay_label_set_changed": replay_label_set_changed,
            "replay_fingerprint": replay_fingerprint or None,
            "empty_generated_labels": bool(payload.get("run_round3_replay_batch") and not latest_labels),
            "generated_label_count": len(latest_labels),
            "new_top_candidate_ids": [],
            "summary": session.last_summary,
            "next_action": session.next_action,
            "candidate_selection_plan": session.evidence_snapshots.get("candidate_selection_plan"),
            "eval_cache_preflight": session.evidence_snapshots.get("eval_cache_preflight"),
            "preflight_diff": self._cache_preflight_diff(session.evidence_snapshots.get("eval_cache_preflight", {})),
            "synthesized_candidates": session.evidence_snapshots.get("auto_synthesis")
            or session.evidence_snapshots.get("synthesized_candidates"),
            "round3_context": {
                "artifact_path": context.get("artifact_path"),
                "latest_run_id": latest_run,
                "latest_profit": latest.get("profit"),
                "latest_max_drawdown": graph.get("max_drawdown"),
                "recommendations": recommendations,
            },
        }

    def _continue_round4_session_inline(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        operation: Dict[str, Any],
        official_ingest_summary: str,
    ) -> Dict[str, Any]:
        summaries: List[str] = []
        if official_ingest_summary:
            summaries.append(official_ingest_summary)
        context = self._round4_counterparty_context()
        summaries.append(
            "Round 4 counterparty context refreshed: "
            f"{context.get('participant_count', 0)} participants, "
            f"{context.get('trade_count', 0)} trades, "
            f"top pairs {len(context.get('top_pairs', []))}."
        )
        self._checkpoint_operation(session, operation, phase="round4_context", summary=summaries[-1], step_index=1)

        synth_summary = ""
        previous_batch_id = self._latest_synthesized_batch(session).get("batch_id")
        synth_attempted = False
        if self._round3_should_auto_synthesize(session, payload):
            synth_attempted = True
            synth_summary = self._maybe_auto_synthesize(session, payload)
            if synth_summary:
                summaries.append(synth_summary)
                self._checkpoint_operation(session, operation, phase="round4_synthesis", summary=synth_summary, step_index=2)

        latest_batch = self._latest_synthesized_batch(session)
        latest_batch_id = latest_batch.get("batch_id")
        fresh_synth_batch = (not synth_attempted) or latest_batch_id != previous_batch_id
        raw_latest_labels = [str(label) for label in latest_batch.get("candidate_labels", []) if label] if fresh_synth_batch else []
        latest_labels = self._latest_synthesized_batch_labels(session, include_all=True) if fresh_synth_batch else []
        candidate_preflight: Dict[str, Any] = {}
        if raw_latest_labels:
            candidate_preflight = self._candidate_preflight_filter_labels(
                session,
                raw_latest_labels,
                source_context="round4_counterparty_replay_screening",
            )
            latest_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
            if candidate_preflight.get("blocked_candidate_count"):
                summaries.append(
                    f"Candidate preflight blocked {candidate_preflight.get('blocked_candidate_count')} failed Round 4 labels."
                )
        candidate_composition = self._candidate_selection_composition(session, latest_labels) if raw_latest_labels else {}
        session.evidence_snapshots["round4_counterparty_context"] = {
            "artifact_paths": {},
            **context,
            "generated_at": utc_now_iso(),
        }
        if raw_latest_labels:
            session.evidence_snapshots["candidate_selection_plan"] = {
                "session_id": session.session_id,
                "source_summary": "Prepared Round 4 synthesized candidates for counterparty replay screening.",
                "evaluate_latest_synthesized_only": True,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "input_candidate_labels": list(raw_latest_labels),
                "input_candidate_count": len(raw_latest_labels),
                "candidate_preflight": candidate_preflight,
                "candidate_composition": candidate_composition,
                "budget_plan": {
                    "planner_kind": "round4_counterparty_replay_only",
                    "legacy_idea_library_enabled": False,
                    "legacy_round_aware_enabled": False,
                    "expected_completed_report_count": 0,
                    "recommended_next_gate": "run_round4_replay_batch",
                },
                "generated_at": utc_now_iso(),
            }
            session.evidence_snapshots["eval_cache_preflight"] = {
                "session_id": session.session_id,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "candidate_composition": candidate_composition,
                "budget_plan": session.evidence_snapshots["candidate_selection_plan"]["budget_plan"],
                "cache_policy": self._cache_policy(session),
                "hit_count": 0,
                "miss_count": 0,
                "checks": [],
                "round4_replay_only": True,
                "generated_at": utc_now_iso(),
            }
            self.store.save(session)

        replay_summary = ""
        replay_label_set_changed = False
        replay_fingerprint = ""
        if bool(payload.get("run_round4_replay_batch")):
            if latest_labels:
                replay_payload = {
                    "session_id": session.session_id,
                    "_operation_id": operation.get("operation_id"),
                    "candidate_labels": latest_labels,
                    "queue_shares": payload.get("queue_shares") or [0.0, 0.25, 0.50],
                    "include_taker": True,
                    "include_day3_q25": True,
                    "timestamp_max": payload.get("timestamp_max") or ROUND4_OFFICIAL_HORIZON_TIMESTAMP,
                    "market_trade_lag": payload.get("market_trade_lag") or 1,
                    "deep_pair_proxy_fills": False,
                    "timeout_seconds": payload.get("timeout_seconds") or 60,
                    "response_mode": payload.get("response_mode") or "artifact_only",
                }
                replay_fingerprint = self._replay_sweep_fingerprint("round4", latest_labels, replay_payload)
                replay_label_set_changed = self._replay_fingerprint_changed(
                    session,
                    "round4_replay_candidates",
                    replay_fingerprint,
                )
                replay = self.run_round4_replay_batch(replay_payload)
                session = self.store.load(session.session_id)
                replay_summary = str(replay.get("summary") or "")
                if replay_summary:
                    summaries.append(replay_summary)
                    self._checkpoint_operation(session, operation, phase="round4_replay", summary=replay_summary, step_index=3)
            else:
                replay_summary = "Round 4 replay skipped: no eligible synthesized labels; algorithm.py fallback disabled."
                summaries.append(replay_summary)
                self._checkpoint_operation(session, operation, phase="round4_replay_skipped", summary=replay_summary, step_index=3)

        session.last_summary = " ".join(summaries)
        session.status = "paused"
        session.next_action = "run_round4_replay_batch" if latest_labels and not replay_summary else "get_round4_context"
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "frontier_changed": replay_label_set_changed,
            "replay_label_set_changed": replay_label_set_changed,
            "replay_fingerprint": replay_fingerprint or None,
            "empty_generated_labels": bool(payload.get("run_round4_replay_batch") and not latest_labels),
            "generated_label_count": len(latest_labels),
            "new_top_candidate_ids": [],
            "summary": session.last_summary,
            "next_action": session.next_action,
            "candidate_selection_plan": session.evidence_snapshots.get("candidate_selection_plan"),
            "eval_cache_preflight": session.evidence_snapshots.get("eval_cache_preflight"),
            "preflight_diff": self._cache_preflight_diff(session.evidence_snapshots.get("eval_cache_preflight", {})),
            "synthesized_candidates": session.evidence_snapshots.get("auto_synthesis"),
            "round4_context": {
                "participant_count": context.get("participant_count"),
                "top_participants": context.get("top_participants", [])[:5],
                "top_pairs": context.get("top_pairs", [])[:5],
                "policy": context.get("policy", {}),
            },
        }

    def _continue_round5_session_inline(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        operation: Dict[str, Any],
        official_ingest_summary: str,
    ) -> Dict[str, Any]:
        summaries: List[str] = []
        if official_ingest_summary:
            summaries.append(official_ingest_summary)
        summaries.append("Round 5 replay lane ready: day 2/3 discovery, day 4 holdout, official-short timestamp supported.")
        self._checkpoint_operation(session, operation, phase="round5_context", summary=summaries[-1], step_index=1)

        raw_labels = self._resolve_candidate_label_inputs(payload.get("round_aware_candidate_labels", []))
        if not raw_labels:
            raw_labels = self._latest_synthesized_batch_labels(session, include_all=True)
        candidate_preflight: Dict[str, Any] = {}
        latest_labels = list(raw_labels)
        if raw_labels:
            candidate_preflight = self._candidate_preflight_filter_labels(
                session,
                raw_labels,
                source_context="round5_replay_screening",
            )
            latest_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
            if candidate_preflight.get("blocked_candidate_count"):
                summaries.append(
                    f"Candidate preflight blocked {candidate_preflight.get('blocked_candidate_count')} failed Round 5 labels."
                )
            session.evidence_snapshots["candidate_selection_plan"] = {
                "session_id": session.session_id,
                "source_summary": "Prepared Round 5 candidate labels for all-product replay screening.",
                "evaluate_latest_synthesized_only": True,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "input_candidate_labels": list(raw_labels),
                "input_candidate_count": len(raw_labels),
                "candidate_preflight": candidate_preflight,
                "budget_plan": {
                    "planner_kind": "round5_replay_only",
                    "legacy_idea_library_enabled": False,
                    "legacy_round_aware_enabled": False,
                    "expected_completed_report_count": 0,
                    "recommended_next_gate": "run_round5_replay_batch",
                },
                "generated_at": utc_now_iso(),
            }
            session.evidence_snapshots["eval_cache_preflight"] = {
                "session_id": session.session_id,
                "candidate_labels": list(latest_labels),
                "candidate_count": len(latest_labels),
                "cache_policy": self._cache_policy(session),
                "hit_count": 0,
                "miss_count": 0,
                "checks": [],
                "round5_replay_only": True,
                "generated_at": utc_now_iso(),
            }
            self.store.save(session)

        replay_summary = ""
        replay_label_set_changed = False
        replay_fingerprint = ""
        if bool(payload.get("run_round5_replay_batch")):
            if latest_labels:
                replay_payload = {
                    "session_id": session.session_id,
                    "_operation_id": operation.get("operation_id"),
                    "candidate_labels": latest_labels,
                    "queue_shares": payload.get("queue_shares") or [0.0, 0.25],
                    "include_taker": True,
                    "include_day4_q25": True,
                    "timestamp_max": payload.get("timestamp_max") or ROUND5_FULL_HORIZON_TIMESTAMP,
                    "market_trade_lag": payload.get("market_trade_lag") or 1,
                    "timeout_seconds": payload.get("timeout_seconds") or 90,
                    "response_mode": payload.get("response_mode") or "artifact_only",
                }
                replay_fingerprint = self._replay_sweep_fingerprint("round5", latest_labels, replay_payload)
                replay_label_set_changed = self._replay_fingerprint_changed(
                    session,
                    "round5_replay_candidates",
                    replay_fingerprint,
                )
                replay = self.run_round5_replay_batch(replay_payload)
                session = self.store.load(session.session_id)
                replay_summary = str(replay.get("summary") or "")
                if replay_summary:
                    summaries.append(replay_summary)
                    self._checkpoint_operation(session, operation, phase="round5_replay", summary=replay_summary, step_index=3)
            else:
                replay_summary = "Round 5 replay skipped: no eligible candidate labels; use agent_recipes via run_algorithm_autoresearch_experiments."
                summaries.append(replay_summary)
                self._checkpoint_operation(session, operation, phase="round5_replay_skipped", summary=replay_summary, step_index=3)

        session.last_summary = " ".join(summaries)
        session.status = "paused"
        session.next_action = "run_algorithm_autoresearch_experiments" if not latest_labels else "run_round5_replay_batch"
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "frontier_changed": replay_label_set_changed,
            "replay_label_set_changed": replay_label_set_changed,
            "replay_fingerprint": replay_fingerprint or None,
            "empty_generated_labels": bool(payload.get("run_round5_replay_batch") and not latest_labels),
            "generated_label_count": len(latest_labels),
            "new_top_candidate_ids": [],
            "summary": session.last_summary,
            "next_action": session.next_action,
            "candidate_selection_plan": session.evidence_snapshots.get("candidate_selection_plan"),
            "eval_cache_preflight": session.evidence_snapshots.get("eval_cache_preflight"),
            "preflight_diff": self._cache_preflight_diff(session.evidence_snapshots.get("eval_cache_preflight", {})),
            "synthesized_candidates": session.evidence_snapshots.get("auto_synthesis"),
            "round5_context": {
                "historical_root": str(DEFAULT_ROUND5_ROOT),
                "official_logs_root": str(DEFAULT_ROUND5_OFFICIAL_LOGS_ROOT),
                "official_short_timestamp_max": ROUND5_OFFICIAL_HORIZON_TIMESTAMP,
                "full_live_timestamp_max": ROUND5_FULL_HORIZON_TIMESTAMP,
            },
        }

    def _start_detached_continue_session(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        fingerprint: str,
    ) -> Dict[str, Any]:
        return self._start_detached_operation(
            session,
            tool_name="continue_session",
            payload=payload,
            fingerprint=fingerprint,
        )

    def _start_detached_operation(
        self,
        session: SessionState,
        *,
        tool_name: str,
        payload: Dict[str, Any],
        fingerprint: str,
    ) -> Dict[str, Any]:
        """Launch a CLI worker and persist enough metadata to recover later."""
        operation_id = f"op_{uuid4().hex[:12]}"
        artifact_dir = self.store.artifact_dir(session.session_id)
        safe_tool_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in tool_name)
        input_path = artifact_dir / f"{safe_tool_name}_{operation_id}_input.json"
        output_path = artifact_dir / f"{safe_tool_name}_{operation_id}_output.json"
        cancel_path = artifact_dir / f"{safe_tool_name}_{operation_id}_cancel.json"
        operation_payload = dict(payload)
        operation_payload.pop("detach", None)
        operation_payload["_internal_detached_worker"] = True
        operation_payload["_operation_id"] = operation_id
        operation_payload["_cancel_path"] = str(cancel_path)
        operation_payload["_stale_operation_timeout_seconds"] = float(
            payload.get("stale_operation_timeout_seconds") or DEFAULT_DETACHED_OPERATION_STALE_SECONDS
        )
        input_path.write_text(json.dumps(operation_payload, indent=2, sort_keys=True))
        operation = self._begin_operation(
            session,
            tool_name=tool_name,
            payload=operation_payload,
            fingerprint=fingerprint,
            detached=True,
            operation_id=operation_id,
            output_path=output_path,
        )
        operation["input_path"] = str(input_path)
        operation["cancel_path"] = str(cancel_path)
        operation["stale_timeout_seconds"] = float(operation_payload["_stale_operation_timeout_seconds"])
        session.evidence_snapshots["active_operation"] = operation
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        session.last_summary = f"Detached {tool_name} started as {operation_id}."
        session.next_action = "get_session_status"
        self.store.save(session)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        process = subprocess.Popen(
            [
                sys.executable,
                str(SCRIPTS / "prosperity_research_cli.py"),
                tool_name,
                "--input-file",
                str(input_path),
                "--output",
                str(output_path),
            ],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        operation["process_id"] = process.pid
        operation["process_command"] = [sys.executable, str(SCRIPTS / "prosperity_research_cli.py"), tool_name]
        operation["process_started_at"] = utc_now_iso()
        session.evidence_snapshots["active_operation"] = operation
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        return self._detached_operation_response(session, operation)

    def _detached_operation_response(
        self,
        session: SessionState,
        operation: Dict[str, Any],
        reused: bool = False,
    ) -> Dict[str, Any]:
        compact_operation = self._compact_operation(operation)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "detached": True,
            "operation": compact_operation,
            "polling": {
                "status_tool": "get_compact_session_status",
                "status_payload": {"session_id": session.session_id},
                "artifact_resource": f"prosperityResearch://session_artifacts/{session.session_id}",
                "diagnostics_resource": f"prosperityResearch://session_diagnostics/{session.session_id}",
                "output_path": compact_operation.get("output_path"),
                "retry_rule": "poll status/output artifacts before retrying the same long-running MCP call",
            },
            "summary": (
                f"Reused running operation {operation.get('operation_id')}."
                if reused
                else f"Detached {operation.get('tool_name')} launched as {operation.get('operation_id')}."
            ),
            "next_action": "get_session_status",
        }

    def _begin_operation(
        self,
        session: SessionState,
        tool_name: str,
        payload: Dict[str, Any],
        fingerprint: str,
        detached: bool,
        operation_id: str = "",
        output_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        existing = session.evidence_snapshots.get("active_operation", {})
        existing_output = None
        if isinstance(existing, dict) and operation_id and existing.get("operation_id") == operation_id:
            existing_output = existing.get("output_path")
        operation = {
            "operation_id": operation_id or f"op_{uuid4().hex[:12]}",
            "tool_name": tool_name,
            "fingerprint": fingerprint,
            "status": "running",
            "detached": detached,
            "started_at": utc_now_iso(),
            "last_heartbeat_at": utc_now_iso(),
            "stale_timeout_seconds": float(
                payload.get("stale_operation_timeout_seconds")
                or payload.get("_stale_operation_timeout_seconds")
                or DEFAULT_DETACHED_OPERATION_STALE_SECONDS
            ),
            "phase": "starting",
            "step_index": 0,
            "summary": "Operation started.",
            "payload": self._operation_payload_preview(payload),
        }
        if payload.get("_cancel_path"):
            operation["cancel_path"] = str(payload.get("_cancel_path"))
        if output_path is not None:
            operation["output_path"] = str(output_path)
        elif existing_output:
            operation["output_path"] = str(existing_output)
        session.evidence_snapshots["active_operation"] = operation
        session.status = "running"
        session.next_action = "get_session_status"
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        return operation

    def _checkpoint_operation(
        self,
        session: SessionState,
        operation: Dict[str, Any],
        phase: str,
        summary: str,
        step_index: int,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        operation["phase"] = phase
        operation["summary"] = summary
        operation["step_index"] = step_index
        operation["last_heartbeat_at"] = utc_now_iso()
        if extra:
            operation.update(extra)
        session.evidence_snapshots["active_operation"] = operation
        session.status = "running"
        session.next_action = "get_session_status"
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        self._raise_if_operation_cancelled(session, operation)

    def _checkpoint_active_operation(
        self,
        session_id: Optional[str],
        *,
        phase: str,
        summary: str,
        step_index: int,
        progress: Optional[Dict[str, Any]] = None,
        candidate_selection_plan: Optional[Dict[str, Any]] = None,
        operation_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            return
        session = self.store.load(str(session_id))
        operation = session.evidence_snapshots.get("active_operation")
        if not isinstance(operation, dict) or operation.get("status") != "running":
            return
        expected_operation_id = str(operation_id or "")
        actual_operation_id = str(operation.get("operation_id") or "")
        if expected_operation_id and actual_operation_id and expected_operation_id != actual_operation_id:
            return
        if not expected_operation_id and bool(operation.get("detached")) and actual_operation_id:
            return
        extra: Dict[str, Any] = {}
        if progress is not None:
            extra["progress"] = progress
        if candidate_selection_plan is not None:
            extra["candidate_selection_plan"] = candidate_selection_plan
        self._checkpoint_operation(
            session,
            operation,
            phase=phase,
            summary=summary,
            step_index=step_index,
            extra=extra,
        )

    def _complete_operation(
        self,
        session: SessionState,
        operation: Dict[str, Any],
        status: str,
        summary: str,
        error: Optional[str] = None,
    ) -> None:
        operation["status"] = status
        operation["phase"] = "done" if status == "completed" else ("cancelled" if status == "cancelled" else "failed")
        operation["summary"] = summary
        operation["completed_at"] = utc_now_iso()
        operation["last_heartbeat_at"] = operation["completed_at"]
        if error:
            operation["error"] = error
        session.evidence_snapshots["active_operation"] = operation
        if status in {"failed", "cancelled"}:
            session.status = "paused"
            session.next_action = "get_session_status"
        elif status == "completed":
            session.status = "paused"
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)

    def _refresh_active_operation(self, session: SessionState) -> Optional[Dict[str, Any]]:
        operation = session.evidence_snapshots.get("active_operation")
        if not isinstance(operation, dict):
            return None
        if operation.get("status") in {"completed", "failed", "cancelled"}:
            return operation
        cancel_metadata = self._operation_cancel_metadata(operation)
        if cancel_metadata is not None:
            operation.update(cancel_metadata)
            session.evidence_snapshots["active_operation"] = operation
            self.store.save(session)
        if self._reconcile_operation_from_completed_replay(session, operation):
            return operation
        output_path_raw = operation.get("output_path")
        if not output_path_raw:
            self._mark_operation_stale_if_needed(session, operation)
            return operation
        output_path = Path(str(output_path_raw))
        if not output_path.exists():
            self._mark_operation_stale_if_needed(session, operation)
            return operation
        try:
            payload = self.store.read_json_with_retry(output_path)
        except (json.JSONDecodeError, OSError):
            self._mark_operation_stale_if_needed(session, operation)
            return operation
        changed = False
        if isinstance(payload, dict) and payload.get("updated_at"):
            operation["last_heartbeat_at"] = str(payload.get("updated_at"))
        if isinstance(payload, dict) and payload.get("cancel_requested"):
            operation["cancel_requested"] = True
            operation["cancel_requested_at"] = payload.get("cancel_requested_at") or operation.get("cancel_requested_at")
        if isinstance(payload, dict) and payload.get("status") == "running":
            operation["phase"] = str(payload.get("phase") or operation.get("phase") or "running")
            operation["summary"] = str(payload.get("summary") or operation.get("summary") or "Detached operation running.")
            operation["step_index"] = payload.get("step_index", operation.get("step_index", 0))
            if payload.get("progress") is not None:
                operation["progress"] = payload.get("progress")
        if self._reconcile_operation_from_completed_replay(session, operation):
            return operation
        if isinstance(payload, dict) and payload.get("status") == "cancelled":
            operation["status"] = "cancelled"
            operation["phase"] = "cancelled"
            operation["summary"] = str(payload.get("summary") or "Detached operation cancelled.")
            operation["error"] = str(payload.get("error") or payload.get("summary") or "Detached operation cancelled.")
            session.status = "paused"
            session.next_action = "get_session_status"
            changed = True
        elif isinstance(payload, dict) and payload.get("ok") is False:
            operation["status"] = "failed"
            operation["phase"] = "failed"
            operation["summary"] = str(payload.get("error") or "Detached operation failed.")
            operation["error"] = str(payload.get("error") or "Detached operation failed.")
            session.status = "paused"
            session.next_action = "get_session_status"
            changed = True
        elif isinstance(payload, dict) and payload.get("status") == "running":
            operation["status"] = "running"
            operation["phase"] = str(payload.get("phase") or operation.get("phase") or "running")
            operation["summary"] = str(payload.get("summary") or operation.get("summary") or "Detached operation running.")
            operation["step_index"] = payload.get("step_index", operation.get("step_index", 0))
            if payload.get("progress") is not None:
                operation["progress"] = payload.get("progress")
            if payload.get("eval_cache_preflight") is not None:
                operation["eval_cache_preflight"] = payload.get("eval_cache_preflight")
            if payload.get("preflight_diff") is not None:
                operation["preflight_diff"] = payload.get("preflight_diff")
            if payload.get("candidate_selection_plan") is not None:
                operation["candidate_selection_plan"] = payload.get("candidate_selection_plan")
            if operation.get("cancel_requested"):
                operation["phase"] = "cancel_requested"
                operation["summary"] = (
                    f"Cancel requested for {operation.get('operation_id')}: "
                    f"{operation.get('cancel_reason') or 'waiting for worker checkpoint'}"
                )
            changed = True
            if changed:
                session.evidence_snapshots["active_operation"] = operation
                self.store.save(session)
            self._mark_operation_stale_if_needed(session, operation)
            return operation
        else:
            operation["status"] = "completed"
            operation["phase"] = "done"
            if isinstance(payload, dict):
                operation["summary"] = str(payload.get("summary") or payload.get("last_summary") or "Detached operation completed.")
            session.status = "paused"
            session.next_action = "get_session_status"
            changed = True
        operation["completed_at"] = utc_now_iso()
        if changed:
            session.evidence_snapshots["active_operation"] = operation
            self.store.save(session)
        return operation

    def _reconcile_operation_from_completed_replay(
        self,
        session: SessionState,
        operation: Dict[str, Any],
    ) -> bool:
        if operation.get("status") != "running":
            return False
        progress = operation.get("progress", {}) if isinstance(operation.get("progress"), dict) else {}
        phase = str(operation.get("phase") or "")
        tool_name = str(operation.get("tool_name") or "")
        replay_round = str(progress.get("replay_round") or "")
        if replay_round != "ROUND_5" and "round5_replay" not in phase and tool_name != "run_round5_replay_batch":
            return False
        snapshot = session.evidence_snapshots.get("round5_replay_candidates", {})
        artifact_path: Optional[Path] = None
        report: Dict[str, Any] = {}
        if isinstance(snapshot, dict) and str(snapshot.get("status") or "") == "completed":
            artifact_path_raw = snapshot.get("artifact_path")
            if artifact_path_raw:
                candidate_path = Path(str(artifact_path_raw))
                if candidate_path.exists() and candidate_path.is_file():
                    try:
                        candidate_report = self.store.read_json_with_retry(candidate_path)
                    except (json.JSONDecodeError, OSError):
                        candidate_report = {}
                    if isinstance(candidate_report, dict) and str(candidate_report.get("status") or "") == "completed":
                        artifact_path = candidate_path
                        report = candidate_report
        if artifact_path is None:
            recovered = self._completed_round5_replay_artifact_for_operation(session, operation)
            if recovered is None:
                return False
            artifact_path, report = recovered
            self._persist_replay_sweep_progress(
                session_id=session.session_id,
                snapshot_key="round5_replay_candidates",
                batch_kind=str(report.get("batch_kind") or "round5_replay_candidate_sweep"),
                artifact_path=artifact_path,
                report=report,
                status="completed",
            )
            refreshed_session = self.store.load(session.session_id)
            session.evidence_snapshots = refreshed_session.evidence_snapshots
            session.experiments = refreshed_session.experiments
            session.candidate_frontier = refreshed_session.candidate_frontier
            session.rejected_candidates = refreshed_session.rejected_candidates
            snapshot = session.evidence_snapshots.get("round5_replay_candidates", {})
        started_at = self._parse_cache_timestamp(operation.get("started_at"))
        snapshot_at = self._parse_cache_timestamp(
            snapshot.get("updated_at") or snapshot.get("generated_at") or report.get("generated_at")
        )
        if started_at is not None and snapshot_at is not None and snapshot_at < started_at:
            return False
        operation["status"] = "completed"
        operation["phase"] = "done"
        operation["summary"] = (
            f"Reconciled completed Round 5 replay sweep artifact {artifact_path.name}: "
            f"{report.get('summary') or snapshot.get('summary') or 'completed replay sweep'}"
        )
        operation["completed_at"] = utc_now_iso()
        operation["last_heartbeat_at"] = operation["completed_at"]
        operation["reconciled_from_artifact_path"] = str(artifact_path)
        session.evidence_snapshots["active_operation"] = operation
        session.status = "paused"
        session.next_action = "get_session_status"
        self._update_session_metrics(session)
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        return True

    def _completed_round5_replay_artifact_for_operation(
        self,
        session: SessionState,
        operation: Dict[str, Any],
    ) -> Optional[tuple[Path, Dict[str, Any]]]:
        artifact_dir = self.store.artifact_dir(session.session_id)
        if not artifact_dir.exists():
            return None
        started_at = self._parse_cache_timestamp(operation.get("started_at"))
        candidates: List[tuple[float, Path, Dict[str, Any]]] = []
        for pattern in ("round5_replay_candidate_sweep_*.json", "round5_replay_batch_*.json"):
            for path in artifact_dir.glob(pattern):
                if not path.is_file():
                    continue
                try:
                    report = self.store.read_json_with_retry(path)
                except (json.JSONDecodeError, OSError):
                    continue
                if not isinstance(report, dict) or str(report.get("status") or "completed") != "completed":
                    continue
                generated_at = self._parse_cache_timestamp(report.get("generated_at"))
                if started_at is not None and generated_at is not None and generated_at < started_at:
                    continue
                try:
                    mtime = path.stat().st_mtime
                except OSError:
                    mtime = 0.0
                candidates.append((mtime, path, report))
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], str(item[1])))
        _, artifact_path, report = candidates[-1]
        return artifact_path, report

    def _operation_cancel_metadata(self, operation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cancel_path_raw = operation.get("cancel_path")
        if not cancel_path_raw:
            operation_id = str(operation.get("operation_id") or "")
            candidate_paths = []
            for key in ("output_path", "input_path"):
                raw_path = operation.get(key)
                if raw_path and operation_id:
                    candidate_paths.append(Path(str(raw_path)).parent / f"{operation_id}_cancel.json")
            for candidate_path in candidate_paths:
                if candidate_path.exists():
                    cancel_path_raw = str(candidate_path)
                    operation["cancel_path"] = cancel_path_raw
                    break
        if not cancel_path_raw:
            return None
        cancel_path = Path(str(cancel_path_raw))
        if not cancel_path.exists():
            return None
        try:
            payload = self.store.read_json_with_retry(cancel_path)
        except (json.JSONDecodeError, OSError):
            payload = {}
        reason = str(payload.get("reason") or "operation cancelled")
        return {
            "cancel_requested": True,
            "cancel_requested_at": payload.get("requested_at") or operation.get("cancel_requested_at") or utc_now_iso(),
            "cancel_reason": reason,
        }

    def _raise_if_operation_cancelled(self, session: SessionState, operation: Dict[str, Any]) -> None:
        cancel_metadata = self._operation_cancel_metadata(operation)
        if cancel_metadata is None:
            return
        operation.update(cancel_metadata)
        operation["summary"] = f"Cancellation requested: {cancel_metadata['cancel_reason']}"
        session.evidence_snapshots["active_operation"] = operation
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        raise OperationCancelled(operation["summary"])

    def _mark_operation_stale_if_needed(self, session: SessionState, operation: Dict[str, Any]) -> bool:
        if operation.get("status") != "running":
            return False
        heartbeat = self._parse_cache_timestamp(operation.get("last_heartbeat_at") or operation.get("started_at"))
        if heartbeat is None:
            return False
        stale_timeout = float(operation.get("stale_timeout_seconds") or DEFAULT_DETACHED_OPERATION_STALE_SECONDS)
        age_seconds = (datetime.now(timezone.utc) - heartbeat).total_seconds()
        if age_seconds <= stale_timeout:
            return False
        operation["status"] = "failed"
        operation["phase"] = "stale"
        operation["stale_reason"] = "heartbeat_timeout"
        operation["summary"] = f"Detached operation stale after {age_seconds:.0f}s without heartbeat."
        operation["completed_at"] = utc_now_iso()
        session.evidence_snapshots["active_operation"] = operation
        session.status = "paused"
        session.next_action = "get_session_status"
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        return True

    def _write_detached_operation_progress(self, session: SessionState, operation: Dict[str, Any]) -> None:
        if not operation.get("detached") or not operation.get("output_path"):
            return
        output_path = Path(str(operation["output_path"]))
        status = str(operation.get("status") or "running")
        updated_at = utc_now_iso()
        if status == "running":
            operation["last_heartbeat_at"] = updated_at
        heartbeat_at = str(operation.get("last_heartbeat_at") or updated_at)
        payload = {
            "ok": status == "completed" if status in {"completed", "failed", "cancelled"} else None,
            "status": status,
            "session_id": session.session_id,
            "tool": operation.get("tool_name"),
            "operation_id": operation.get("operation_id"),
            "phase": operation.get("phase"),
            "step_index": operation.get("step_index", 0),
            "summary": operation.get("summary"),
            "progress": operation.get("progress"),
            "updated_at": updated_at,
            "last_heartbeat_at": heartbeat_at,
            "stale_timeout_seconds": operation.get("stale_timeout_seconds"),
            "cancel_requested": operation.get("cancel_requested", False),
            "cancel_requested_at": operation.get("cancel_requested_at"),
            "candidate_selection_plan": operation.get("candidate_selection_plan"),
            "eval_cache_preflight": operation.get("eval_cache_preflight"),
            "preflight_diff": operation.get("preflight_diff"),
        }
        self.store.write_json_atomic(output_path, payload)

    def _operation_fingerprint(self, tool_name: str, payload: Dict[str, Any]) -> str:
        normalized = {
            key: value
            for key, value in payload.items()
            if key not in {"detach", "_internal_detached_worker", "_operation_id"}
        }
        return sha256_text(stable_json({"tool_name": tool_name, "payload": normalized}))

    def _operation_payload_preview(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        preview = {
            key: value
            for key, value in payload.items()
            if key
            not in {
                "official_result_records",
                "_internal_detached_worker",
                "_operation_id",
                "_cancel_path",
                "_stale_operation_timeout_seconds",
            }
        }
        if "official_result_records" in payload:
            preview["official_result_record_count"] = len(list(payload.get("official_result_records") or []))
        return preview

    def _compact_operation(self, operation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "operation_id": operation.get("operation_id"),
            "tool_name": operation.get("tool_name"),
            "status": operation.get("status"),
            "detached": operation.get("detached", False),
            "phase": operation.get("phase"),
            "step_index": operation.get("step_index"),
            "started_at": operation.get("started_at"),
            "completed_at": operation.get("completed_at"),
            "last_heartbeat_at": operation.get("last_heartbeat_at"),
            "stale_timeout_seconds": operation.get("stale_timeout_seconds"),
            "stale_reason": operation.get("stale_reason"),
            "process_id": operation.get("process_id"),
            "input_path": operation.get("input_path"),
            "cancel_path": operation.get("cancel_path"),
            "cancel_requested": operation.get("cancel_requested", False),
            "cancel_requested_at": operation.get("cancel_requested_at"),
            "cancel_reason": operation.get("cancel_reason"),
            "summary": operation.get("summary"),
            "error": operation.get("error"),
            "output_path": operation.get("output_path"),
            "reconciled_from_artifact_path": operation.get("reconciled_from_artifact_path"),
            "progress": operation.get("progress"),
            "candidate_selection_plan": operation.get("candidate_selection_plan"),
            "eval_cache_preflight": operation.get("eval_cache_preflight"),
            "preflight_diff": operation.get("preflight_diff"),
        }

    def get_session_status(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("get_session_status", payload)
        session = self.store.load(payload["session_id"])
        active_operation = self._refresh_active_operation(session)
        include_details = bool(payload.get("include_details", False))
        session_metrics = self._ensure_session_metrics(session, force=include_details)
        if bool(payload.get("compact", False)):
            return self._compact_session_status(session, active_operation, session_metrics)
        if include_details:
            semantic_fingerprint_health = self._semantic_fingerprint_health()
            promotion_dashboard_unique = self._promotion_hit_rate_dashboard(session, mode="unique_label")
            promotion_dashboard = self._promotion_hit_rate_dashboard(session, history_data=self.history_store.load())
            next_alpha_campaigns = self._next_alpha_campaigns(session, dashboard=promotion_dashboard_unique)
            official_bundle_preview = self._official_rerun_bundle(
                session,
                limit=5,
                persist=False,
                logs_root=self._official_logs_root_for_session(session),
            )
            session.evidence_snapshots["semantic_fingerprint_health"] = semantic_fingerprint_health
            session.evidence_snapshots["promotion_hit_rate_dashboard"] = promotion_dashboard
            session.evidence_snapshots["promotion_hit_rate_dashboard_unique_label"] = promotion_dashboard_unique
            session.evidence_snapshots["next_alpha_campaigns"] = next_alpha_campaigns
            session.evidence_snapshots["official_rerun_bundle_preview"] = official_bundle_preview
            self.store.save(session)
        else:
            semantic_fingerprint_health = dict(session.evidence_snapshots.get("semantic_fingerprint_health", {}))
            promotion_dashboard = dict(session.evidence_snapshots.get("promotion_hit_rate_dashboard", {}))
            promotion_dashboard_unique = dict(session.evidence_snapshots.get("promotion_hit_rate_dashboard_unique_label", {}))
            next_alpha_campaigns = dict(session.evidence_snapshots.get("next_alpha_campaigns", {}))
            official_bundle_preview = dict(session.evidence_snapshots.get("official_rerun_bundle_preview", {}))
        response = {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "objective": session.objective,
            "products": session.products,
            "dataset_scope": session.dataset_scope,
            "updated_at": session.updated_at,
            "evaluated_count": int(session_metrics.get("tested_unique_count", 0)),
            "evaluated_count_source": str(session_metrics.get("tested_unique_count_source") or "fresh_evaluation_only"),
            "evaluated_count_cumulative": int(session_metrics.get("all_sources_tested_unique_count", 0)),
            "evaluated_replay_count": int(session_metrics.get("evaluated_unique_replay_label_count", 0)),
            "evaluated_unique_replay_labels": list(session_metrics.get("evaluated_unique_replay_labels", [])),
            "replay_sweep_count": int(session_metrics.get("replay_sweep_count", 0)),
            "latest_replay": dict(session_metrics.get("replay", {})),
            "selected_tested_count": int(session_metrics.get("evaluation_totals", {}).get("selected_tested_count", 0)),
            "completed_report_count": int(session_metrics.get("evaluation_totals", {}).get("completed_report_count", 0)),
            "selected_tested_count_cumulative": int(session_metrics.get("cumulative_evaluation_totals", {}).get("selected_tested_count", 0)),
            "completed_report_count_cumulative": int(session_metrics.get("cumulative_evaluation_totals", {}).get("completed_report_count", 0)),
            "generated_count": int(session_metrics.get("generated_unique_count", 0)),
            "experiment_count": len(session.experiments),
            "top_candidate_count": len(session.candidate_frontier),
            "rejected_count": len(session.rejected_candidates),
            "next_action": session.next_action,
            "terminal_next_action": dict(session.evidence_snapshots.get("terminal_next_action", {})),
            "last_summary": session.last_summary,
            "frontier_source": self._frontier_source(session),
            "latest_eval_source": session_metrics.get("latest_eval_source"),
            "latest_gate": session_metrics.get("latest_gate"),
            "claim_ready": bool(session_metrics.get("claim_ready", False)),
            "claim_ready_flags": dict(session_metrics.get("claim_ready_flags", {})),
            "replay_claim_ready": bool(session_metrics.get("replay_claim_ready", False)),
            "replay_claim_ready_flags": dict(session_metrics.get("replay_claim_ready_flags", {})),
            "stale_evidence_count": int(session_metrics.get("stale_evidence_count", 0)),
            "duplicate_evaluation_fingerprint_count": int(session_metrics.get("duplicate_evaluation_fingerprint_count", 0)),
            "cache_hit_count": int(session_metrics.get("cache_hit_count", 0)),
            "cache_summary": dict(session_metrics.get("cache_summary", {})),
            "validation_summary": dict(session_metrics.get("validation_summary", {})),
            "adaptive_local_search_summary": dict(session_metrics.get("adaptive_local_search_summary", {})),
            "semantic_fingerprint_health": semantic_fingerprint_health,
            "promotion_hit_rate_dashboard": promotion_dashboard,
            "promotion_hit_rate_dashboard_unique_label": promotion_dashboard_unique,
            "next_alpha_campaigns": next_alpha_campaigns,
            "official_rerun_bundle_preview": official_bundle_preview,
            "snapshot_freshness": dict(session_metrics.get("snapshot_freshness", {})),
            "canonical_frontier": dict(session_metrics.get("canonical_frontier", {})),
            "manual_quarantined_families": list(session.constraints.get("manual_quarantined_families", [])),
            "candidate_selection_plan": dict(session.evidence_snapshots.get("candidate_selection_plan", {})),
            "fresh_counts": {
                "generated_unique_count": int(session_metrics.get("generated_unique_count", 0)),
                "tested_unique_count": int(session_metrics.get("tested_unique_count", 0)),
                "selected_tested_count": int(session_metrics.get("evaluation_totals", {}).get("selected_tested_count", 0)),
                "completed_report_count": int(session_metrics.get("evaluation_totals", {}).get("completed_report_count", 0)),
                "evaluated_unique_replay_label_count": int(session_metrics.get("evaluated_unique_replay_label_count", 0)),
                "evaluated_unique_replay_labels": list(session_metrics.get("evaluated_unique_replay_labels", [])),
                "replay": dict(session_metrics.get("replay", {})),
                "idea_library": dict(session_metrics.get("idea_library", {})),
                "round_aware": dict(session_metrics.get("round_aware", {})),
                "evaluation_totals": dict(session_metrics.get("evaluation_totals", {})),
            },
            "cumulative_counts": {
                "tested_unique_count": int(session_metrics.get("all_sources_tested_unique_count", 0)),
                "selected_tested_count": int(session_metrics.get("cumulative_evaluation_totals", {}).get("selected_tested_count", 0)),
                "completed_report_count": int(session_metrics.get("cumulative_evaluation_totals", {}).get("completed_report_count", 0)),
                "idea_library": dict(session_metrics.get("cumulative_idea_library", {})),
                "round_aware": dict(session_metrics.get("cumulative_round_aware", {})),
                "evaluation_totals": dict(session_metrics.get("cumulative_evaluation_totals", {})),
            },
            "active_operation": self._compact_operation(active_operation) if active_operation is not None else None,
        }
        if include_details:
            response["evidence_snapshots"] = session.evidence_snapshots
            response["session_metrics"] = session_metrics
            response["latest_generated_batch"] = session.generated_batches[-1] if session.generated_batches else None
        return response

    def get_compact_session_status(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("get_compact_session_status", payload)
        session = self.store.load(payload["session_id"])
        active_operation = self._refresh_active_operation(session)
        session_metrics = self._ensure_session_metrics(session, force=False)
        return self._compact_session_status(
            session,
            active_operation,
            session_metrics,
            include_replay_rows=bool(payload.get("include_replay_rows", False)),
        )

    def _compact_session_status(
        self,
        session: SessionState,
        active_operation: Optional[Dict[str, Any]],
        session_metrics: Dict[str, Any],
        *,
        include_replay_rows: bool = False,
    ) -> Dict[str, Any]:
        compact_operation = self._compact_operation(active_operation) if active_operation is not None else None
        progress_operation = self._operation_progress_summary(compact_operation)
        return {
            "session_id": session.session_id,
            "status": session.status,
            "session_role": session.session_role,
            "next_action": session.next_action,
            "terminal_next_action": dict(session.evidence_snapshots.get("terminal_next_action", {})),
            "last_summary": session.last_summary,
            "updated_at": session.updated_at,
            "dataset_scope": session.dataset_scope,
            "counts": {
                "generated_unique": int(session_metrics.get("generated_unique_count", 0)),
                "tested_unique": int(session_metrics.get("tested_unique_count", 0)),
                "evaluated_unique_replay_labels": int(session_metrics.get("evaluated_unique_replay_label_count", 0)),
                "replay_sweeps": int(session_metrics.get("replay_sweep_count", 0)),
                "completed_reports": int(session_metrics.get("evaluation_totals", {}).get("completed_report_count", 0)),
                "experiments": len(session.experiments),
                "frontier": len(session.candidate_frontier),
                "rejected": len(session.rejected_candidates),
            },
            "replay": self._compact_replay_metrics(
                dict(session_metrics.get("replay", {})),
                include_rows=include_replay_rows,
            ),
            "latest_eval_source": session_metrics.get("latest_eval_source"),
            "latest_gate": session_metrics.get("latest_gate"),
            "claim_ready": bool(session_metrics.get("claim_ready", False)),
            "replay_claim_ready": bool(session_metrics.get("replay_claim_ready", False)),
            "replay_claim_ready_flags": dict(session_metrics.get("replay_claim_ready_flags", {})),
            "active_operation": progress_operation,
            "active_operation_progress": progress_operation,
            "resource_hints": {
                "status": f"prosperityResearch://session_status/{session.session_id}",
                "diagnostics": f"prosperityResearch://session_diagnostics/{session.session_id}",
                "artifacts": f"prosperityResearch://session_artifacts/{session.session_id}",
            },
        }

    def _compact_replay_metrics(self, replay: Dict[str, Any], *, include_rows: bool = False) -> Dict[str, Any]:
        rows = list(replay.get("rows", [])) if isinstance(replay.get("rows"), list) else []
        if not include_rows:
            replay.pop("rows", None)
        replay["row_count"] = len(rows)
        return replay

    def _operation_progress_summary(self, operation: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(operation, dict):
            return None
        return {
            key: operation.get(key)
            for key in (
                "operation_id",
                "tool_name",
                "status",
                "detached",
                "phase",
                "step_index",
                "started_at",
                "completed_at",
                "summary",
                "error",
                "progress",
                "last_heartbeat_at",
                "stale_timeout_seconds",
                "stale_reason",
                "process_id",
                "input_path",
                "cancel_path",
                "cancel_requested",
                "cancel_requested_at",
                "cancel_reason",
                "output_path",
                "reconciled_from_artifact_path",
            )
            if operation.get(key) is not None
        }

    def cancel_session_operation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("cancel_session_operation", payload)
        session = self.store.load(payload["session_id"])
        operation = self._refresh_active_operation(session)
        if not isinstance(operation, dict):
            raise ValueError(f"Session {session.session_id} has no active operation")
        expected_operation_id = payload.get("operation_id")
        if expected_operation_id and str(expected_operation_id) != str(operation.get("operation_id")):
            raise ValueError(
                f"Active operation mismatch: {operation.get('operation_id')} != {expected_operation_id}"
            )
        if operation.get("status") in {"completed", "failed", "cancelled"}:
            return {
                "session_id": session.session_id,
                "cancel_requested": False,
                "operation": self._compact_operation(operation),
                "summary": f"Operation {operation.get('operation_id')} already {operation.get('status')}.",
            }
        cancel_path_raw = operation.get("cancel_path")
        if not cancel_path_raw:
            cancel_path_raw = str(self.store.artifact_dir(session.session_id) / f"{operation.get('operation_id')}_cancel.json")
            operation["cancel_path"] = cancel_path_raw
        cancel_payload = {
            "session_id": session.session_id,
            "operation_id": operation.get("operation_id"),
            "reason": str(payload.get("reason") or "cancel requested by user"),
            "requested_at": utc_now_iso(),
        }
        self.store.write_json_atomic(Path(str(cancel_path_raw)), cancel_payload)
        operation["cancel_requested"] = True
        operation["cancel_requested_at"] = cancel_payload["requested_at"]
        operation["cancel_reason"] = cancel_payload["reason"]
        operation["summary"] = f"Cancel requested for {operation.get('operation_id')}: {operation['cancel_reason']}"
        session.evidence_snapshots["active_operation"] = operation
        self.store.save(session)
        self._write_detached_operation_progress(session, operation)
        return {
            "session_id": session.session_id,
            "cancel_requested": True,
            "operation": self._compact_operation(operation),
            "summary": operation["summary"],
            "next_action": "get_session_status",
        }

    def _ensure_session_metrics(self, session: SessionState, *, force: bool = False) -> Dict[str, Any]:
        previous = dict(session.evidence_snapshots.get("session_metrics", {}))
        cache_key = self._session_metrics_cache_key(session)
        if not force and previous.get("_metrics_cache_key") == cache_key:
            return dict(previous)
        self._update_session_metrics(session)
        session_metrics = session.evidence_snapshots.get("session_metrics", {})
        if isinstance(session_metrics, dict):
            session_metrics["_metrics_cache_key"] = cache_key
        if session_metrics != previous:
            self.store.save(session)
        return dict(session_metrics)

    def _session_metrics_cache_key(self, session: SessionState) -> str:
        payload = {
            "experiment_count": len(session.experiments),
            "experiments": [
                {
                    "id": exp.experiment_id,
                    "kind": exp.experiment_kind,
                    "fingerprint": exp.fingerprint,
                    "artifacts": exp.artifact_paths,
                    "cache": exp.cache_metadata,
                }
                for exp in session.experiments
            ],
            "generated_batches": [
                {
                    "id": batch.get("batch_id"),
                    "labels": batch.get("candidate_labels", []),
                    "realized": batch.get("realized_synthesis_cluster_coverage")
                    or batch.get("realized_cluster_coverage"),
                }
                for batch in session.generated_batches
            ],
            "frontier_count": len(session.candidate_frontier),
            "rejected_count": len(session.rejected_candidates),
            "replay_snapshots": self._replay_snapshot_cache_key(session),
            "replay_metrics_index": session.evidence_snapshots.get("replay_metrics_index", {}),
            "snapshot_keys": sorted(key for key in session.evidence_snapshots if key != "session_metrics"),
        }
        return sha256_text(stable_json(payload))

    def _replay_snapshot_cache_key(self, session: SessionState) -> Dict[str, Any]:
        keys = (
            "round3_replay_candidates",
            "round4_replay_candidates",
            "round5_replay_candidates",
            "round3_replay_batch",
            "round4_replay_batch",
            "round5_replay_batch",
        )
        result: Dict[str, Any] = {}
        for key in keys:
            snapshot = session.evidence_snapshots.get(key, {})
            if not isinstance(snapshot, dict) or not snapshot:
                continue
            result[key] = {
                "artifact_path": snapshot.get("artifact_path"),
                "candidate_label": snapshot.get("candidate_label"),
                "candidate_labels": snapshot.get("candidate_labels", []),
                "candidate_count": snapshot.get("candidate_count"),
                "pass_count": snapshot.get("pass_count"),
                "response_mode": snapshot.get("response_mode"),
                "replay_fingerprint": snapshot.get("replay_fingerprint"),
                "generated_at": snapshot.get("generated_at"),
            }
        return result

    def _replay_artifact_cache_key(self, session: SessionState) -> List[Dict[str, Any]]:
        artifact_dir = self.store.artifact_dir(session.session_id)
        entries: List[Dict[str, Any]] = []
        for pattern in ("round3_replay_candidate_sweep_*.json", "round4_replay_candidate_sweep_*.json"):
            for path in artifact_dir.glob(pattern):
                try:
                    stat = path.stat()
                except OSError:
                    continue
                entries.append({"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
        entries.sort(key=lambda item: str(item.get("name") or ""))
        return entries

    def refresh_official_promotion_calibration(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(payload.get("mode") or "rebuild")
        calibration = self._refresh_official_promotion_calibration(mode)
        return {
            "mode": mode,
            "calibration_path": str(DEFAULT_OFFICIAL_PROMOTION_CALIBRATION),
            "calibration_kind": str(calibration.get("calibration_kind") or "unknown"),
            "promotion_floors": dict(calibration.get("promotion_floors", {})),
            "sources": dict(calibration.get("sources", {})),
            "summary": (
                "Rebuilt official promotion calibration from source artifacts and reloaded service state."
                if mode == "rebuild"
                else "Reloaded official promotion calibration from persisted file."
            ),
        }

    def get_top_candidates(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("get_top_candidates", payload)
        session = self.store.load(payload["session_id"])
        limit = max(1, int(payload.get("limit", 5)))
        if self._apply_replay_gate_demotions(session):
            self.store.save(session)
        visible_frontier = self._visible_candidate_frontier(session)
        return {
            "session_id": session.session_id,
            "candidates": [asdict(candidate) for candidate in visible_frontier[:limit]],
            "replay_gate_excluded_labels": [
                candidate.label for candidate in session.candidate_frontier if self._candidate_replay_disqualification(session, candidate.label)
            ],
            "official_rerun_bundle_preview": self._official_rerun_bundle(
                session,
                limit=limit,
                persist=False,
                logs_root=self._official_logs_root_for_session(session),
            ),
        }

    def report_promotion_hit_rates(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("report_promotion_hit_rates", payload)
        session = self.store.load(payload["session_id"])
        mode = str(payload.get("mode") or "event")
        return {
            "session_id": session.session_id,
            "promotion_hit_rate_dashboard": self._promotion_hit_rate_dashboard(
                session,
                limit=int(payload.get("limit") or 20),
                mode=mode,
            ),
        }

    def generate_official_rerun_bundle(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("generate_official_rerun_bundle", payload)
        session = self.store.load(payload["session_id"])
        self._apply_replay_gate_demotions(session)
        bundle = self._official_rerun_bundle(
            session,
            limit=max(1, int(payload.get("limit") or 5)),
            persist=True,
            logs_root=self._official_logs_root_for_session(session, payload.get("logs_root")),
            baseline_run_ids=[str(item) for item in payload.get("baseline_run_ids", []) if item],
            candidate_labels=self._resolve_candidate_label_inputs(payload.get("candidate_labels", [])),
        )
        session.evidence_snapshots["official_rerun_bundle"] = bundle
        session.last_summary = f"Built official rerun bundle with {bundle.get('candidate_count', 0)} wait_official candidates."
        self.store.save(session)
        return {"session_id": session.session_id, **bundle}

    def request_patch_plan(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("request_patch_plan", payload)
        session = self.store.load(payload["session_id"])
        candidate_id = str(payload.get("candidate_id") or "").strip()
        candidate_label = str(payload.get("candidate_label") or "").strip()
        if not candidate_id and not candidate_label:
            raise ValueError("request_patch_plan requires candidate_id or candidate_label")
        self._apply_replay_gate_demotions(session)
        candidate = self._resolve_candidate(session, candidate_id or None, candidate_label or None)
        if candidate is None:
            if candidate_id:
                raise ValueError(f"Unknown candidate_id: {candidate_id}")
            raise ValueError(f"Unknown candidate_label: {candidate_label}")
        promotion = candidate.metadata.get("promotion", {})
        promotion_decision = promotion.get("decision")
        if promotion_decision not in {"promote", "baseline_reference", "wait_official"}:
            raise ValueError(
                f"Patch plan blocked for {candidate.label}: promotion gate status is {promotion_decision or 'unknown'}"
            )
        gated_wait_official = promotion_decision == "wait_official"
        files = self._files_likely_affected(candidate)
        plan_steps = self._implementation_steps(candidate)
        verification_steps = self._verification_steps(session, candidate)
        risks = list(candidate.main_risks)
        if not risks:
            risks = ["Needs fresh local approval before implementation."]
        diff = self._candidate_patch_diff(candidate)

        return {
            "session_id": session.session_id,
            "candidate_id": candidate.candidate_id,
            "candidate_label": candidate.label,
            "patch_plan_kind": "gated_wait_official_diff" if gated_wait_official else "implementation_plan",
            "promotion_gate_status": promotion_decision,
            "official_gate_required": gated_wait_official,
            "blocked_from_live_patch": gated_wait_official,
            "promotion_bypass": False,
            "plan_title": f"Implement {candidate.label}",
            "implementation_steps": plan_steps,
            "files_likely_affected": files,
            "verification_steps": verification_steps,
            "known_risks": risks,
            "implementation_diff": diff,
            "gated_diff_note": (
                "Diff is for review only until candidate-bound official evidence promotes this wait_official candidate."
                if gated_wait_official
                else ""
            ),
        }

    def export_session_report(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("export_session_report", payload)
        session = self.store.load(payload["session_id"])
        report_format = payload.get("format", "markdown")
        if report_format == "json":
            report = json.dumps(
                {
                    "session": asdict(session),
                },
                indent=2,
                sort_keys=True,
            )
        elif report_format == "markdown":
            report = self._render_markdown_report(session)
        else:
            raise ValueError(f"Unsupported format: {report_format}")

        return {
            "session_id": session.session_id,
            "format": report_format,
            "report": report,
        }

    def ingest_official_results(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("ingest_official_results", payload)
        session = self.store.load(payload["session_id"])
        records = list(payload.get("records") or [])
        if not records:
            raise ValueError("records required")
        ingested = self._ingest_official_result_records(session, records)
        promotion_summary = self._apply_promotion_gate(session)
        session.last_summary = f"{ingested} {promotion_summary}".strip()
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "ingested_count": len(records),
            "summary": ingested,
            "promotion_summary": session.evidence_snapshots.get("promotion_gate", {}),
        }

    def record_official_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("record_official_batch", payload)
        session = self.store.load(payload["session_id"])
        candidate_label, record = self._record_official_batch_internal(session, payload)
        promotion_summary = self._apply_promotion_gate(session)
        session.last_summary = f"Recorded official batch for {candidate_label}. {promotion_summary}".strip()
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "candidate_label": candidate_label,
            "record": record,
            "promotion_summary": session.evidence_snapshots.get("promotion_gate", {}),
        }

    def generate_candidate_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("generate_candidate_batch", payload)
        session = self.store.load(payload["session_id"])
        if self._is_round3_session(session) and not any(
            spec.product_family == "round3" for spec in self.candidate_registry.values()
        ):
            self._synthesize_round3_candidates(
                session,
                payload,
                max_variants=max(1, int(payload.get("batch_size", session.max_candidates_per_batch))),
                mode=str(payload.get("synthesis_mode") or "auto"),
                snapshot_key="auto_synthesis",
                batch_prefix="round3_synth",
                source="generate_candidate_batch_bootstrap",
            )
        batch = self._generate_candidate_batch_internal(
            session,
            batch_size=int(payload.get("batch_size", session.max_candidates_per_batch)),
            include_rejected=bool(payload.get("include_rejected", False)),
            focus_family=payload.get("focus_family"),
            exclude_labels=self._requested_exclude_labels(session, payload),
            include_historical_controls=self._include_historical_controls(session, payload),
            persist=bool(payload.get("persist", True)),
            allow_quarantined=bool(payload.get("allow_quarantined", False)),
        )
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {"session_id": session.session_id, **batch}

    def attach_session_artifact(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("attach_session_artifact", payload)
        session = self.store.load(payload["session_id"])
        artifact_type = str(payload["artifact_type"])
        source_artifact_path = Path(str(payload["artifact_path"])).resolve()
        if not source_artifact_path.exists():
            raise ValueError(f"Artifact path does not exist: {source_artifact_path}")
        source = str(payload.get("source") or "manual_attach")
        data = json.loads(source_artifact_path.read_text())
        if artifact_type == "idea_library":
            artifact = normalize_idea_library_artifact(data)
            artifact_path = self._persist_idea_library_artifact(session, artifact)
            tested_count = len(self._idea_library_tested_labels(artifact))
            experiment_artifact_paths = {"idea_library_summary": str(artifact_path)}
            validation_baseline = self._validation_baseline_for_paths(experiment_artifact_paths)
            session.evidence_snapshots["idea_library"] = {
                "artifact_paths": experiment_artifact_paths,
                "best_candidate": artifact.get("best_candidate", {}).get("label") if artifact.get("best_candidate") else None,
                "ranked_count": len(artifact.get("ranked_candidates", [])),
                "source": source,
                "gate": "shortlist_gate",
                "dataset_scope": dict(session.dataset_scope),
            }
            self._stamp_snapshot_artifacts(
                session,
                "idea_library",
                experiment_artifact_paths,
                artifact_type="idea_library",
                source=source,
                validation_baseline=validation_baseline,
            )
            session.candidate_frontier = self._extract_candidates(artifact, session.max_candidates_per_batch, session=session)
            self._attach_motif_panel_reports(session)
            session.rejected_candidates = self._extract_rejected_candidates(artifact)
            summary = (
                f"Attached idea-library artifact from {source} with "
                f"{tested_count} tested candidates and {len(artifact.get('ranked_candidates', []))} ranked candidates."
            )
            experiment_kind = "idea_library_attach"
            script_path = str(artifact_path)
            self._record_idea_library_metrics(session, artifact, artifact_path=str(artifact_path), source=source)
        elif artifact_type == "round_aware":
            artifact, artifact_path, merged = self._persist_round_aware_artifact(
                session,
                data,
                incoming_path=source_artifact_path,
                source=source,
            )
            round_summary = summarize_round_aware(artifact)
            tested_count = len(self._round_aware_tested_labels(artifact))
            experiment_artifact_paths = {"round_aware_lane_approval": str(artifact_path)}
            validation_baseline = self._validation_baseline_for_paths(experiment_artifact_paths)
            session.evidence_snapshots["round_aware"] = {
                "artifact_paths": experiment_artifact_paths,
                **round_summary,
                "source": source,
                "gate": "bulk_gate",
                "dataset_scope": dict(session.dataset_scope),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round_aware",
                experiment_artifact_paths,
                artifact_type="round_aware",
                source=source,
                validation_baseline=validation_baseline,
            )
            self._attach_round_aware_reports(session, artifact)
            summary = (
                f"Attached round-aware artifact from {source} with "
                f"{tested_count} tested candidates and {round_summary['candidate_count']} candidate reports."
            )
            if merged:
                summary = f"{summary} Merged with prior round-aware evidence.".strip()
            experiment_kind = "round_aware_attach"
            script_path = str(artifact_path)
            self._record_round_aware_metrics(session, artifact, artifact_path=str(artifact_path), source=source)
        else:
            raise ValueError(f"Unsupported artifact_type: {artifact_type}")

        session.experiments.append(
            self._new_experiment_record(
                session,
                experiment_kind=experiment_kind,
                fingerprint=self.store.compute_experiment_fingerprint(
                    artifact_path,
                    {"artifact_type": artifact_type, "source": source},
                    session.dataset_scope,
                ),
                command=["attach_session_artifact", artifact_type, str(artifact_path)],
                script_path=script_path,
                artifact_paths=experiment_artifact_paths,
                summary=summary,
                validation_baseline=validation_baseline,
            )
        )
        promotion_summary = self._apply_promotion_gate(session)
        if promotion_summary:
            summary = f"{summary} {promotion_summary}".strip()
        session.last_summary = summary
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "artifact_type": artifact_type,
            "artifact_path": str(artifact_path),
            "source_artifact_path": str(source_artifact_path),
            "summary": summary,
        }

    def synthesize_candidate_variants(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("synthesize_candidate_variants", payload)
        session = self.store.load(payload["session_id"])
        if self._is_round3_session(session) or self._is_round4_session(session):
            round_name = self._dataset_scope_round(session) or "ROUND_3"
            max_variants = max(1, int(payload.get("max_variants", 3)))
            mode = str(payload.get("mode") or "auto")
            synthesis = self._synthesize_round3_candidates(
                session,
                payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="synthesized_candidates",
                batch_prefix="round4_synth" if round_name == "ROUND_4" else "round3_synth",
                source="round4_manual_synth" if round_name == "ROUND_4" else "manual_synth",
                round_name=round_name,
            )
            session.last_summary = (
                f"{round_name.replace('_', ' ')} synthesized {len(synthesis['variants'])} candidate variants "
                f"from {', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "parent_labels": synthesis["parent_labels"],
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "round": round_name,
                "legacy_pepper_osmium_synthesis_disabled": True,
            }
        if self._is_round5_session(session):
            max_variants = max(1, int(payload.get("max_variants", 3)))
            mode = str(payload.get("mode") or "auto")
            synthesis = self._synthesize_round5_candidates(
                session,
                payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="synthesized_candidates",
                batch_prefix="round5_synth",
                source="round5_manual_synth",
            )
            session.last_summary = (
                f"ROUND 5 synthesized {len(synthesis['variants'])} current-algorithm candidate variants "
                f"from {', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "parent_labels": synthesis["parent_labels"],
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "round": "ROUND_5",
                "legacy_pepper_osmium_synthesis_disabled": True,
                "first_class_round5_synthesis": True,
                "next_action": "run_round5_replay_batch" if synthesis["variants"] else "run_algorithm_autoresearch_experiments",
            }
        parents = list(payload.get("parent_labels") or [])
        mode = str(payload.get("mode") or "auto")
        if not parents:
            parents = self._preferred_parent_labels(
                session,
                mode,
                max_variants=max(1, int(payload.get("max_variants", 3))),
            )
        pre_synthesis_forecast = self._pre_synthesis_coverage_forecast(
            session,
            parents,
            mode=mode,
            max_variants=max(1, int(payload.get("max_variants", 3))),
        )
        recipe_budget_controls = self._synthesis_recipe_budget_controls(
            session,
            payload,
            max_variants=max(1, int(payload.get("max_variants", 3))),
        )
        variants = synthesize_variants(
            parents,
            max_variants=max(1, int(payload.get("max_variants", 3))),
            mode=mode,
            recipe_budget_controls=recipe_budget_controls,
            registry=self.candidate_registry,
        )
        self.candidate_registry = load_candidate_registry()
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        session.evidence_snapshots["synthesized_candidates"] = {
            "parent_labels": parents,
            "variant_count": len(variants),
            "mode": str(payload.get("mode") or "auto"),
            "variants": variants,
            "recipe_budget_controls": recipe_budget_controls,
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"synth_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": self._session_focus_family(session),
                    "candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                }
            )
            batch_index = len(session.generated_batches) - 1
            preflight_summary = self._apply_candidate_preflight_to_generated_batch(
                session,
                batch_index,
                source_context="manual_synth",
            )
            session.evidence_snapshots["synthesized_candidates"]["candidate_preflight"] = preflight_summary
            panel_summary = self._apply_motif_panel_to_generated_batch(
                session,
                variants,
                batch_index,
                source="manual_synth",
            )
        else:
            panel_summary = ""
        session.last_summary = f"Synthesized {len(variants)} candidate variants from {', '.join(parents)}. {panel_summary}".strip()
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "parent_labels": parents,
            "variant_count": len(variants),
            "variants": variants,
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }

    def generate_around_candidate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("generate_around_candidate", payload)
        session = self.store.load(payload["session_id"])
        if self._is_round3_session(session) or self._is_round4_session(session):
            round_name = self._dataset_scope_round(session) or "ROUND_3"
            anchor_label = self._resolve_round_synthesis_anchor_label(session, payload)
            round_payload = dict(payload)
            round_payload["parent_labels"] = [anchor_label]
            max_variants = max(1, int(payload.get("max_variants", 4) or 4))
            mode = str(payload.get("mode") or "auto")
            synthesis = self._synthesize_round3_candidates(
                session,
                round_payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="generate_around_candidate",
                batch_prefix="round4_around" if round_name == "ROUND_4" else "round3_around",
                source="round4_generate_around_candidate" if round_name == "ROUND_4" else "generate_around_candidate",
                round_name=round_name,
            )
            session.evidence_snapshots["generate_around_candidate"]["anchor_label"] = anchor_label
            session.evidence_snapshots["generate_around_candidate"]["anchor_resolution"] = {
                "requested_candidate_id": payload.get("candidate_id"),
                "requested_candidate_label": payload.get("candidate_label"),
                "resolved_anchor_label": anchor_label,
                "algorithm_anchor_first_class": anchor_label.startswith("algo_exp_"),
            }
            session.last_summary = (
                f"{round_name.replace('_', ' ')} generated {len(synthesis['variants'])} variants around "
                f"{', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "anchor_label": anchor_label,
                "parent_labels": synthesis["parent_labels"],
                "fallback_parent_labels": [],
                "local_neighbors": [],
                "local_neighbor_details": [],
                "excluded_local_neighbors": [],
                "local_search_controls": {},
                "adaptive_local_search": {"used": False, "reason": "round3_template_synthesis"},
                "local_search_telemetry": {},
                "local_search_summary": {"selected_neighbor_count": 0, "excluded_neighbor_count": 0},
                "radius": 0,
                "parent_window": len(synthesis["parent_labels"]),
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "round": round_name,
                "legacy_pepper_osmium_synthesis_disabled": True,
            }
        if self._is_round5_session(session):
            anchor_label = self._resolve_round_synthesis_anchor_label(session, payload)
            round_payload = dict(payload)
            round_payload["parent_labels"] = [anchor_label]
            max_variants = max(1, int(payload.get("max_variants", 4) or 4))
            mode = str(payload.get("mode") or "auto")
            synthesis = self._synthesize_round5_candidates(
                session,
                round_payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="generate_around_candidate",
                batch_prefix="round5_around",
                source="round5_generate_around_candidate",
            )
            session.evidence_snapshots["generate_around_candidate"]["anchor_label"] = anchor_label
            session.evidence_snapshots["generate_around_candidate"]["anchor_resolution"] = {
                "requested_candidate_id": payload.get("candidate_id"),
                "requested_candidate_label": payload.get("candidate_label"),
                "resolved_anchor_label": anchor_label,
                "algorithm_anchor_first_class": anchor_label.startswith("algo_exp_"),
            }
            session.last_summary = (
                f"ROUND 5 generated {len(synthesis['variants'])} current-algorithm variants around "
                f"{', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "anchor_label": anchor_label,
                "parent_labels": synthesis["parent_labels"],
                "fallback_parent_labels": [],
                "local_neighbors": [],
                "local_neighbor_details": [],
                "excluded_local_neighbors": [],
                "local_search_controls": {},
                "adaptive_local_search": {"used": False, "reason": "round5_current_algorithm_synthesis"},
                "local_search_telemetry": {},
                "local_search_summary": {"selected_neighbor_count": 0, "excluded_neighbor_count": 0},
                "radius": 0,
                "parent_window": len(synthesis["parent_labels"]),
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "round": "ROUND_5",
                "legacy_pepper_osmium_synthesis_disabled": True,
                "first_class_round5_synthesis": True,
                "next_action": "run_round5_replay_batch" if synthesis["variants"] else "run_algorithm_autoresearch_experiments",
            }
        candidate_label = str(payload.get("candidate_label") or "").strip()
        candidate = self._resolve_candidate(session, payload.get("candidate_id"), candidate_label)
        anchor_label = candidate.label if candidate is not None else candidate_label
        self._refresh_candidate_registry_for_session(session)
        if not anchor_label or anchor_label not in self.candidate_registry:
            raise ValueError("candidate_id or known candidate_label required")
        mode = str(payload.get("mode") or "auto")
        local_search_resolution = self._around_candidate_local_search_controls(anchor_label, payload)
        local_search_controls = local_search_resolution["controls"]
        parent_window = max(
            2,
            int(payload.get("parent_window", local_search_controls.radius + 1) or (local_search_controls.radius + 1)),
        )
        neighbor_search = self.history_store.semantic_neighbor_search(
            anchor_label,
            self.candidate_registry,
            limit=max(6, parent_window * 3, local_search_controls.radius * 3),
            controls=local_search_controls,
        )
        local_neighbor_details = list(neighbor_search.get("selected", []))
        excluded_local_neighbors = list(neighbor_search.get("excluded", []))
        local_neighbors = [str(item.get("label", "")) for item in local_neighbor_details if item.get("label")]
        fallback = [
            label
            for label in self._preferred_parent_labels(
                session,
                mode,
                max_variants=max(1, int(payload.get("max_variants", 4))),
            )
            if label != anchor_label
        ]
        if local_search_controls.exclude_negative_neighbors:
            fallback = [
                label
                for label in fallback
                if not self.history_store.local_search_negative_profile(label).get("is_negative")
            ]
        parents = self._dedupe([anchor_label] + local_neighbors + fallback)[:parent_window]
        pre_synthesis_forecast = self._pre_synthesis_coverage_forecast(
            session,
            parents,
            mode=mode,
            max_variants=max(1, int(payload.get("max_variants", 4))),
        )
        local_search_summary = {
            "selected_neighbor_count": len(local_neighbor_details),
            "excluded_neighbor_count": len(excluded_local_neighbors),
            "descendant_neighbor_count": sum(
                1 for item in local_neighbor_details if item.get("descendant_depth") is not None
            ),
            "negative_neighbor_excluded_count": sum(
                1 for item in excluded_local_neighbors if item.get("exclusion_reason") == "negative_neighbor"
            ),
        }
        recipe_budget_controls = self._synthesis_recipe_budget_controls(
            session,
            payload,
            max_variants=max(1, int(payload.get("max_variants", 4))),
        )
        variants = synthesize_variants(
            parents[:parent_window],
            max_variants=max(1, int(payload.get("max_variants", 4))),
            mode=mode,
            recipe_budget_controls=recipe_budget_controls,
            registry=self.candidate_registry,
        )
        self.candidate_registry = load_candidate_registry()
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        session.evidence_snapshots["generate_around_candidate"] = {
            "anchor_label": anchor_label,
            "parent_labels": parents,
            "fallback_parent_labels": fallback,
            "local_neighbors": local_neighbors,
            "local_neighbor_details": local_neighbor_details,
            "excluded_local_neighbors": excluded_local_neighbors,
            "local_search_controls": asdict(local_search_controls),
            "adaptive_local_search": local_search_resolution["adaptive"],
            "local_search_summary": local_search_summary,
            "variant_count": len(variants),
            "mode": mode,
            "radius": local_search_controls.radius,
            "parent_window": parent_window,
            "variants": variants,
            "recipe_budget_controls": recipe_budget_controls,
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"around_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": self._session_focus_family(session),
                    "candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                }
            )
            batch_index = len(session.generated_batches) - 1
            preflight_summary = self._apply_candidate_preflight_to_generated_batch(
                session,
                batch_index,
                source_context="generate_around_candidate",
            )
            session.evidence_snapshots["generate_around_candidate"]["candidate_preflight"] = preflight_summary
            panel_summary = self._apply_motif_panel_to_generated_batch(
                session,
                variants,
                batch_index,
                source="generate_around_candidate",
            )
        else:
            panel_summary = ""
        session.last_summary = f"Generated {len(variants)} variants around {anchor_label}. {panel_summary}".strip()
        self._update_session_metrics(session)
        self._sync_history(session)
        anchor_spec = self.candidate_registry.get(anchor_label)
        anchor_metadata = candidate_metadata_for_path(Path(anchor_spec.path)) if anchor_spec is not None else {}
        telemetry_event = self.history_store.record_local_search_telemetry(
            session_id=session.session_id,
            anchor_label=anchor_label,
            product_family=(anchor_spec.product_family if anchor_spec else "mixed"),
            anchor_kind=(anchor_spec.kind if anchor_spec else "candidate"),
            anchor_recipe=str(anchor_metadata.get("recipe") or (anchor_spec.kind if anchor_spec else "candidate")),
            mode=mode,
            recommended=local_search_resolution["adaptive"],
            resolved_controls=asdict(local_search_controls),
            parent_labels=parents,
            local_neighbor_labels=local_neighbors,
            excluded_neighbor_labels=[
                str(item.get("label", ""))
                for item in excluded_local_neighbors
                if item.get("label")
            ],
            generated_labels=[str(variant.get("label", "")) for variant in variants if variant.get("label")],
            summary=local_search_summary,
        )
        session.evidence_snapshots["generate_around_candidate"]["local_search_telemetry"] = telemetry_event
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "anchor_label": anchor_label,
            "parent_labels": parents,
            "fallback_parent_labels": fallback,
            "local_neighbors": local_neighbors,
            "local_neighbor_details": local_neighbor_details,
            "excluded_local_neighbors": excluded_local_neighbors,
            "local_search_controls": asdict(local_search_controls),
            "adaptive_local_search": local_search_resolution["adaptive"],
            "local_search_telemetry": telemetry_event,
            "local_search_summary": local_search_summary,
            "radius": local_search_controls.radius,
            "parent_window": parent_window,
            "variant_count": len(variants),
            "variants": variants,
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }

    def ablate_candidate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("ablate_candidate", payload)
        session = self.store.load(payload["session_id"])
        if self._is_round3_session(session) or self._is_round4_session(session):
            round_name = self._dataset_scope_round(session) or "ROUND_3"
            anchor_label = self._resolve_round_synthesis_anchor_label(session, payload)
            wall_clock_guard = self._ablation_wall_clock_guard(session, payload)
            round_payload = dict(payload)
            round_payload["parent_labels"] = [anchor_label]
            round_payload["_synthesis_wall_clock_guard"] = wall_clock_guard
            round_payload["_synthesis_deadline_monotonic"] = wall_clock_guard["_deadline_monotonic"]
            max_variants = max(1, int(payload.get("max_variants", 6) or 6))
            synthesis = self._synthesize_round3_candidates(
                session,
                round_payload,
                max_variants=max_variants,
                mode="ablation_only",
                snapshot_key="ablate_candidate",
                batch_prefix="round4_ablate" if round_name == "ROUND_4" else "round3_ablate",
                source="round4_ablate_candidate" if round_name == "ROUND_4" else "ablate_candidate",
                round_name=round_name,
            )
            session.evidence_snapshots["ablate_candidate"]["anchor_label"] = anchor_label
            session.evidence_snapshots["ablate_candidate"]["anchor_resolution"] = {
                "requested_candidate_id": payload.get("candidate_id"),
                "requested_candidate_label": payload.get("candidate_label"),
                "resolved_anchor_label": anchor_label,
                "algorithm_anchor_first_class": anchor_label.startswith("algo_exp_"),
            }
            session.last_summary = (
                f"{round_name.replace('_', ' ')} ablated {len(synthesis['variants'])} variants around "
                f"{', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "anchor_label": anchor_label,
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "wall_clock_guard": synthesis.get("wall_clock_guard", {}),
                "round": round_name,
                "legacy_pepper_osmium_synthesis_disabled": True,
            }
        if self._is_round5_session(session):
            anchor_label = self._resolve_round_synthesis_anchor_label(session, payload)
            round_payload = dict(payload)
            round_payload["parent_labels"] = [anchor_label]
            max_variants = max(1, int(payload.get("max_variants", 6) or 6))
            synthesis = self._synthesize_round5_candidates(
                session,
                round_payload,
                max_variants=max_variants,
                mode="ablation_only",
                snapshot_key="ablate_candidate",
                batch_prefix="round5_ablate",
                source="round5_ablate_candidate",
            )
            session.evidence_snapshots["ablate_candidate"]["anchor_label"] = anchor_label
            session.evidence_snapshots["ablate_candidate"]["anchor_resolution"] = {
                "requested_candidate_id": payload.get("candidate_id"),
                "requested_candidate_label": payload.get("candidate_label"),
                "resolved_anchor_label": anchor_label,
                "algorithm_anchor_first_class": anchor_label.startswith("algo_exp_"),
            }
            session.last_summary = (
                f"ROUND 5 ablated {len(synthesis['variants'])} current-algorithm variants around "
                f"{', '.join(synthesis['parent_labels'])}."
            )
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "anchor_label": anchor_label,
                "variant_count": len(synthesis["variants"]),
                "variants": synthesis["variants"],
                "pre_synthesis_coverage_forecast": synthesis["pre_synthesis_coverage_forecast"],
                "realized_synthesis_cluster_coverage": synthesis["realized_synthesis_cluster_coverage"],
                "round": "ROUND_5",
                "legacy_pepper_osmium_synthesis_disabled": True,
                "first_class_round5_synthesis": True,
                "next_action": "run_round5_replay_batch" if synthesis["variants"] else "run_algorithm_autoresearch_experiments",
            }
        candidate_label = str(payload.get("candidate_label") or "").strip()
        candidate = self._resolve_candidate(session, payload.get("candidate_id"), candidate_label)
        anchor_label = candidate.label if candidate is not None else candidate_label
        self._refresh_candidate_registry_for_session(session)
        if not anchor_label or anchor_label not in self.candidate_registry:
            raise ValueError("candidate_id or known candidate_label required")
        pre_synthesis_forecast = self._pre_synthesis_coverage_forecast(
            session,
            [anchor_label],
            mode="ablation_only",
            max_variants=max(1, int(payload.get("max_variants", 6))),
        )
        recipe_budget_controls = self._synthesis_recipe_budget_controls(
            session,
            payload,
            max_variants=max(1, int(payload.get("max_variants", 6))),
        )
        variants = synthesize_variants(
            [anchor_label],
            max_variants=max(1, int(payload.get("max_variants", 6))),
            mode="ablation_only",
            recipe_budget_controls=recipe_budget_controls,
            registry=self.candidate_registry,
        )
        self.candidate_registry = load_candidate_registry()
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        session.evidence_snapshots["ablate_candidate"] = {
            "anchor_label": anchor_label,
            "variant_count": len(variants),
            "mode": "ablation_only",
            "variants": variants,
            "recipe_budget_controls": recipe_budget_controls,
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"ablate_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": self._session_focus_family(session),
                    "candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                }
            )
            batch_index = len(session.generated_batches) - 1
            preflight_summary = self._apply_candidate_preflight_to_generated_batch(
                session,
                batch_index,
                source_context="ablate_candidate",
            )
            session.evidence_snapshots["ablate_candidate"]["candidate_preflight"] = preflight_summary
            panel_summary = self._apply_motif_panel_to_generated_batch(
                session,
                variants,
                batch_index,
                source="ablate_candidate",
            )
        else:
            panel_summary = ""
        session.last_summary = f"Ablated {anchor_label} into {len(variants)} variants. {panel_summary}".strip()
        self._update_session_metrics(session)
        self._sync_history(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "anchor_label": anchor_label,
            "variant_count": len(variants),
            "variants": variants,
        }

    def quarantine_family(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("quarantine_family", payload)
        session = self.store.load(payload["session_id"])
        product_family = str(payload["product_family"])
        kind = payload.get("kind")
        reason = str(payload.get("reason") or "manual operator quarantine")
        manual = list(session.constraints.get("manual_quarantined_families", []))
        key = {"product_family": product_family, "kind": kind or "*", "reason": reason}
        if key not in manual:
            manual.append(key)
        session.constraints["manual_quarantined_families"] = manual
        record = self.history_store.set_manual_family_quarantine(product_family, reason=reason, kind=kind, source="session_tool")
        session.evidence_snapshots["manual_quarantines"] = {"families": manual}
        session.last_summary = f"Quarantined family {product_family} ({kind or '*'})"
        self._update_session_metrics(session)
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "quarantine": record,
            "manual_quarantined_families": manual,
        }

    def report_unexplained_outcomes(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("report_unexplained_outcomes", payload)
        session = self.store.load(payload["session_id"])
        limit = max(1, int(payload.get("limit", 5)))
        report = self._build_causal_unexplained_report(session, limit)
        artifact_path = self.store.artifact_dir(session.session_id) / "unexplained_outcomes_report.json"
        artifact_path.write_text(json.dumps(report, indent=2, sort_keys=True))
        session.evidence_snapshots["unexplained_outcomes"] = {
            "artifact_path": str(artifact_path),
            "artifact_paths": {"unexplained_outcomes_report": str(artifact_path)},
            **report,
        }
        self._stamp_snapshot_artifacts(
            session,
            "unexplained_outcomes",
            {"unexplained_outcomes_report": str(artifact_path)},
            artifact_type="report",
            source="fresh_evaluation",
        )
        self.store.save(session)
        return {
            "session_id": session.session_id,
            "artifact_path": str(artifact_path),
            **report,
        }

    def report_cache_reuse(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        limit = max(1, int(payload.get("limit", 20) or 20))
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        include_prune = bool(payload.get("prune", False))
        prune_summary = self._prune_artifact_cache(session=session) if include_prune else None
        report = self._build_cache_reuse_report(limit=limit, session=session)
        if prune_summary is not None:
            report["prune_summary"] = prune_summary
        return report

    def report_cache_observability(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        limit = max(1, int(payload.get("limit", 20) or 20))
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        budget_seconds_raw = payload.get("budget_seconds")
        budget_seconds = float(budget_seconds_raw) if budget_seconds_raw is not None else None
        if (
            budget_seconds is not None
            and budget_seconds <= 3600.0
            and not bool(payload.get("force_expensive_scan", False))
        ):
            return self._cache_observability_budget_guard(
                limit=limit,
                session=session,
                budget_seconds=budget_seconds,
            )
        return self._build_cache_observability_report(limit=limit, session=session)

    def _cache_observability_budget_guard(
        self,
        *,
        limit: int,
        session: Optional[SessionState],
        budget_seconds: float,
    ) -> Dict[str, Any]:
        return {
            "generated_at": utc_now_iso(),
            "session_id": session.session_id if session is not None else None,
            "skipped_due_to_budget": True,
            "budget_seconds": budget_seconds,
            "limit": limit,
            "reason": "cache observability performs an expensive full cache scan; one-hour research budgets should use lightweight status/cache preflight instead",
            "safe_alternatives": [
                "get_compact_session_status",
                "preflight_eval_cache",
                "report_cache_reuse",
            ],
            "force_expensive_scan": "set force_expensive_scan=true only outside tight research budgets",
            "cache_dir_exists": self._artifact_cache_dir().exists(),
        }

    def preflight_eval_cache(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self._validate_required("preflight_eval_cache", payload)
        session = self.store.load(payload["session_id"])
        labels = self._resolve_candidate_label_inputs(payload.get("candidate_labels", []))
        if not labels and bool(payload.get("include_latest_generated", True)):
            labels = self._latest_synthesized_batch_labels(
                session,
                include_all=bool(payload.get("evaluate_latest_synthesized_only")),
            )
        if not labels:
            labels = [candidate.label for candidate in session.candidate_frontier[: max(1, session.max_candidates_per_batch)]]
        labels = self._dedupe(labels)
        candidate_preflight = self._candidate_preflight_filter_labels(
            session,
            labels,
            source_context="preflight_eval_cache",
        )
        labels = list(candidate_preflight.get("eligible_candidate_labels", []))
        include_round = payload.get("run_round_aware")
        include_idea = payload.get("run_idea_library")
        if include_round is None and include_idea is None:
            include_round = not self._is_round3_session(session)
            include_idea = not self._is_round3_session(session)
        if self._is_round3_session(session):
            include_round = False
            include_idea = False
        checks = []
        if bool(include_round):
            descriptor = self._round_aware_cache_descriptor(session, labels)
            checks.append(self._cache_preflight_check(session, "round_aware", descriptor))
        if bool(include_idea):
            descriptor = self._idea_library_cache_descriptor(session, labels)
            checks.append(self._cache_preflight_check(session, "idea_library", descriptor))
        hit_count = sum(1 for item in checks if item.get("would_hit"))
        miss_count = len(checks) - hit_count
        result = {
            "session_id": session.session_id,
            "candidate_labels": labels,
            "candidate_count": len(labels),
            "candidate_preflight": candidate_preflight,
            "candidate_composition": self._candidate_selection_composition(session, labels),
            "budget_plan": self._evaluation_budget_plan(
                session,
                labels,
                run_round_aware=bool(include_round),
                run_idea_library=bool(include_idea),
            ),
            "cache_policy": self._cache_policy(session),
            "hit_count": hit_count,
            "miss_count": miss_count,
            "would_skip_all_requested_subprocesses": bool(checks) and miss_count == 0,
            "checks": checks,
            "round3_replay_only": self._is_round3_session(session),
            "generated_at": utc_now_iso(),
        }
        session.evidence_snapshots["eval_cache_preflight"] = result
        self.store.save(session)
        return result

    def get_round3_context(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        latest = max(1, int(payload.get("latest", 5) or 5))
        report = round3_context(
            self._round3_root(payload),
            self._round3_logs_root(payload),
            ROOT / "tasks" / "generated",
            latest=latest,
        )
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        if session is not None:
            artifact_path = self.store.artifact_dir(session.session_id) / "round3_context.json"
            artifact_path.write_text(json.dumps(report, indent=2, sort_keys=True))
            session.evidence_snapshots["round3_context"] = {
                "artifact_path": str(artifact_path),
                "artifact_paths": {"round3_context": str(artifact_path)},
                "latest_run_id": report.get("official", {}).get("latest_run_id"),
                "recommendations": report.get("recommendations", []),
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round3_context",
                {"round3_context": str(artifact_path)},
                artifact_type="round3_context",
                source="fresh_evaluation",
            )
            self.store.save(session)
            report = {**report, "session_id": session.session_id, "artifact_path": str(artifact_path)}
        return report

    def score_round3_official_logs(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        run_ids = [str(item) for item in payload.get("run_ids", []) if str(item).strip()]
        latest = payload.get("latest")
        report = summarize_round3_official_logs(
            self._round3_logs_root(payload),
            run_ids=run_ids or None,
            latest=int(latest) if latest is not None else (None if run_ids else 5),
        )
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        if session is not None:
            artifact_path = self.store.artifact_dir(session.session_id) / "round3_official_logs_summary.json"
            artifact_path.write_text(json.dumps(report, indent=2, sort_keys=True))
            session.evidence_snapshots["round3_official_logs"] = {
                "artifact_path": str(artifact_path),
                "artifact_paths": {"round3_official_logs": str(artifact_path)},
                "latest_run_id": report.get("latest_run_id"),
                "run_count": report.get("run_count"),
                "best_profit": report.get("best_profit"),
                "best_max_drawdown": report.get("best_max_drawdown"),
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round3_official_logs",
                {"round3_official_logs": str(artifact_path)},
                artifact_type="round3_official_logs",
                source="fresh_evaluation",
            )
            self.store.save(session)
            report = {**report, "session_id": session.session_id, "artifact_path": str(artifact_path)}
        return report

    def _candidate_label_for_replay_path(self, candidate_path: Path) -> str:
        loaded_registry = load_candidate_registry()
        loaded_registry.update(self.candidate_registry)
        self.candidate_registry = loaded_registry
        resolved = candidate_path.resolve()
        for label, spec in self.candidate_registry.items():
            try:
                if Path(spec.path).resolve() == resolved:
                    return label
            except OSError:
                continue
        return candidate_path.stem

    def _explicit_replay_candidate_path(self, payload: Dict[str, Any], *, replay_round: str) -> Path:
        raw_path = payload.get("candidate_path")
        if raw_path in (None, ""):
            raise ValueError(
                f"{replay_round} replay requires candidate_labels or candidate_path; "
                "implicit algorithm.py fallback disabled."
            )
        return Path(str(raw_path)).resolve()

    def _replay_response(self, report: Dict[str, Any], response_mode: str) -> Dict[str, Any]:
        mode = response_mode if response_mode in {"full", "compact", "summary", "artifact_only"} else "full"
        if mode == "full":
            return report
        base_keys = [
            "session_id",
            "artifact_path",
            "batch_kind",
            "candidate_label",
            "candidate_labels",
            "candidate_count",
            "candidate_path",
            "batch_id",
            "gate",
            "best_candidate",
            "candidate_metric_summaries",
            "pass_count",
            "response_mode",
            "replay_fingerprint",
            "reused_completed_replay_artifact",
            "cache_metadata",
            "summary",
            "generated_at",
        ]
        compact = {key: report[key] for key in base_keys if key in report}
        if "candidate_metric_summaries" not in compact and "candidate_reports" in report:
            metric_summaries = self._replay_candidate_metric_summaries(
                [candidate for candidate in list(report.get("candidate_reports") or []) if isinstance(candidate, dict)]
            )
            if metric_summaries:
                compact["candidate_metric_summaries"] = metric_summaries
        if mode == "artifact_only":
            return compact
        if "runs" in report:
            compact["run_summaries"] = [self._replay_run_digest(run) for run in list(report.get("runs") or [])]
        if "candidate_reports" in report:
            compact["candidate_reports"] = [
                self._replay_response(candidate_report, "artifact_only")
                for candidate_report in list(report.get("candidate_reports") or [])
                if isinstance(candidate_report, dict)
            ]
        if "counterparty_context" in report:
            context = report.get("counterparty_context", {})
            compact["counterparty_context"] = {
                "counterparty_present": context.get("counterparty_present"),
                "participant_count": context.get("participant_count"),
                "policy": context.get("policy", {}),
            }
        return compact

    def _replay_run_digest(self, run: Dict[str, Any]) -> Dict[str, Any]:
        aggregate = run.get("aggregate", {}) if isinstance(run.get("aggregate"), dict) else {}
        return {
            "name": run.get("name"),
            "artifact_path": run.get("artifact_path"),
            "passive": run.get("passive"),
            "queue_share": run.get("queue_share"),
            "days": run.get("days"),
            "timestamp_max": run.get("timestamp_max"),
            "market_trade_lag": run.get("market_trade_lag"),
            "deep_pair_proxy_fills": run.get("deep_pair_proxy_fills"),
            "final_total_pnl": aggregate.get("final_total_pnl"),
            "max_day_drawdown": aggregate.get("max_day_drawdown"),
            "sharpe_proxy": aggregate.get("sharpe_proxy"),
            "sortino_proxy": aggregate.get("sortino_proxy"),
            "limit_violations": aggregate.get("limit_violations"),
            "max_trader_data_len": aggregate.get("max_trader_data_len"),
        }

    def _replay_metric_digest_from_summary(self, run: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(run, dict):
            return None
        metric_keys = [
            "artifact_path",
            "days",
            "passive",
            "queue_share",
            "timestamp_max",
            "market_trade_lag",
            "deep_pair_proxy_fills",
            "final_total_pnl",
            "max_day_drawdown",
            "sharpe_proxy",
            "sortino_proxy",
            "limit_violations",
            "max_trader_data_len",
        ]
        return {key: run.get(key) for key in metric_keys if key in run}

    def _replay_metric_digest_from_gate(self, gate_metric: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(gate_metric, dict):
            return None
        metric_keys = [
            "final_total_pnl",
            "max_day_drawdown",
            "sharpe_proxy",
            "sortino_proxy",
            "limit_violations",
            "max_trader_data_len",
        ]
        return {key: gate_metric.get(key) for key in metric_keys if key in gate_metric}

    def _product_holdout_failure_signature(self, product_holdout: Any) -> List[Dict[str, Any]]:
        if not isinstance(product_holdout, dict):
            return []
        rows = product_holdout.get("failed_rows", [])
        if not isinstance(rows, list):
            return []
        signature: List[Dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            product = str(row.get("product") or "")
            reasons = sorted(str(reason) for reason in list(row.get("failure_reasons") or []) if reason)
            if not product and not reasons:
                continue
            signature.append(
                {
                    "product": product,
                    "failure_reasons": reasons,
                    "product_pnl": row.get("product_pnl"),
                    "product_max_drawdown": row.get("product_max_drawdown"),
                    "fill_qty": row.get("fill_qty"),
                    "end_position": row.get("end_position"),
                    "end_position_abs_sum": row.get("end_position_abs_sum"),
                }
            )
        signature.sort(key=lambda item: (str(item.get("product") or ""), ",".join(item.get("failure_reasons", []))))
        return signature

    def _failure_signature_keyset(self, signature: List[Dict[str, Any]]) -> set[tuple[str, tuple[str, ...]]]:
        return {
            (
                str(item.get("product") or ""),
                tuple(str(reason) for reason in list(item.get("failure_reasons") or [])),
            )
            for item in signature
        }

    def _replay_candidate_metric_summary(self, report: Dict[str, Any]) -> Dict[str, Any]:
        run_summaries = report.get("run_summaries")
        if not isinstance(run_summaries, list):
            run_summaries = []
        if not run_summaries and isinstance(report.get("runs"), list):
            run_summaries = [
                self._replay_run_digest(run)
                for run in list(report.get("runs") or [])
                if isinstance(run, dict)
            ]
        runs_by_name = {
            str(run.get("name")): run
            for run in run_summaries
            if isinstance(run, dict) and run.get("name")
        }
        gate = report.get("gate", {}) if isinstance(report.get("gate"), dict) else {}
        risk = gate.get("risk_adjusted", {}) if isinstance(gate.get("risk_adjusted"), dict) else {}
        product_holdout = gate.get("per_round_product_holdout", {})

        def metric(name: str) -> Optional[Dict[str, Any]]:
            return (
                self._replay_metric_digest_from_summary(runs_by_name.get(name))
                or self._replay_metric_digest_from_gate(risk.get(name) if isinstance(risk, dict) else None)
            )

        return {
            "candidate_label": report.get("candidate_label"),
            "candidate_path": report.get("candidate_path"),
            "artifact_path": report.get("artifact_path"),
            "batch_id": report.get("batch_id"),
            "pass": gate.get("pass"),
            "hard_safety_pass": gate.get("hard_safety_pass"),
            "taker": metric("taker"),
            "q0": metric("q0"),
            "q10": metric("q10"),
            "q25": metric("q25"),
            "q50": metric("q50"),
            "day2_q25": metric("day2_q25"),
            "day3_q25": metric("day3_q25"),
            "day4_q25": metric("day4_q25"),
            "official_short_horizon": gate.get("official_short_horizon"),
            "product_holdout_pass": product_holdout.get("pass") if isinstance(product_holdout, dict) else None,
            "product_holdout_failure_signature": self._product_holdout_failure_signature(product_holdout),
        }

    def _replay_candidate_metric_summaries(self, reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            self._replay_candidate_metric_summary(report)
            for report in reports
            if isinstance(report, dict)
        ]

    def _replay_candidate_sort_key(self, report: Dict[str, Any]) -> tuple:
        gate = report.get("gate", {}) if isinstance(report.get("gate"), dict) else {}
        risk = gate.get("risk_adjusted", {}) if isinstance(gate.get("risk_adjusted"), dict) else {}
        q25 = risk.get("q25", {}) if isinstance(risk.get("q25"), dict) else {}
        calibrated = gate.get("calibrated_fill_posterior", {}) if isinstance(gate.get("calibrated_fill_posterior"), dict) else {}
        return (
            int(bool(gate.get("pass"))),
            int(bool(gate.get("hard_safety_pass"))),
            float(q25.get("final_total_pnl", calibrated.get("calibrated_expected_pnl", 0.0)) or 0.0),
            -float(q25.get("max_day_drawdown", 0.0) or 0.0),
            str(report.get("candidate_label") or ""),
        )

    def _replay_specs_for_labels(
        self,
        payload: Dict[str, Any],
        labels: List[str],
        *,
        source_context: str,
    ) -> tuple[Optional[SessionState], Dict[str, Any], List[tuple[str, CandidateSpec]], List[str]]:
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        if session is not None:
            self._refresh_candidate_registry_for_session(session)
        else:
            merged = dict(self.candidate_registry)
            merged.update(load_candidate_registry())
            self.candidate_registry = merged
        if session is not None:
            candidate_preflight = self._candidate_preflight_filter_labels(
                session,
                labels,
                source_context=source_context,
            )
            eligible_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
        else:
            candidate_preflight = {"eligible_candidate_labels": list(labels), "blocked_candidate_count": 0}
            eligible_labels = list(labels)
        specs: List[tuple[str, CandidateSpec]] = []
        missing: List[str] = []
        for label in eligible_labels:
            spec = self.candidate_registry.get(label)
            if spec is None:
                missing.append(label)
                continue
            specs.append((label, spec))
        return session, candidate_preflight, specs, missing

    def _persist_replay_sweep_progress(
        self,
        *,
        session_id: Optional[str],
        snapshot_key: str,
        batch_kind: str,
        artifact_path: Path,
        report: Dict[str, Any],
        status: str,
    ) -> None:
        if not session_id:
            return
        session = self.store.load(str(session_id))
        completed_reports = [item for item in report.get("candidate_reports", []) if isinstance(item, dict)]
        completed_labels = [str(item.get("candidate_label") or "") for item in completed_reports if item.get("candidate_label")]
        best = max(completed_reports, key=self._replay_candidate_sort_key) if completed_reports else None
        pass_count = sum(1 for item in completed_reports if bool(item.get("gate", {}).get("pass")))
        candidate_metric_summaries = self._replay_candidate_metric_summaries(completed_reports)
        snapshot = {
            "artifact_path": str(artifact_path),
            "artifact_paths": {snapshot_key: str(artifact_path)},
            "batch_id": report.get("batch_id"),
            "batch_kind": batch_kind,
            "status": status,
            "candidate_labels": list(report.get("candidate_labels", [])),
            "candidate_count": int(report.get("candidate_count", 0) or 0),
            "completed_candidate_labels": completed_labels,
            "completed_candidate_count": len(completed_labels),
            "pass_count": pass_count,
            "response_mode": report.get("response_mode"),
            "replay_fingerprint": report.get("replay_fingerprint"),
            "best_candidate": self._replay_response(best, "artifact_only") if best else None,
            "candidate_metric_summaries": candidate_metric_summaries,
            "summary": report.get("summary"),
            "generated_at": report.get("generated_at") or utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
        session.evidence_snapshots[snapshot_key] = snapshot
        self._stamp_snapshot_artifacts(
            session,
            snapshot_key,
            {snapshot_key: str(artifact_path)},
            artifact_type=batch_kind,
            source="fresh_replay",
        )
        self._upsert_replay_metrics_index(
            session,
            self._replay_metrics_row_from_snapshot(snapshot, batch_kind=batch_kind),
        )
        self._update_session_metrics(session)
        self.store.save(session)

    def _completed_replay_sweep_for_fingerprint(
        self,
        session: Optional[SessionState],
        *,
        snapshot_key: str,
        replay_fingerprint: str,
        response_mode: str,
    ) -> Optional[Dict[str, Any]]:
        if session is None or not replay_fingerprint:
            return None
        candidates: List[Dict[str, Any]] = []
        snapshot = session.evidence_snapshots.get(snapshot_key, {})
        if isinstance(snapshot, dict):
            candidates.append(snapshot)
        index = session.evidence_snapshots.get("replay_metrics_index", {})
        if isinstance(index, dict):
            rows = [row for row in index.get("rows", []) if isinstance(row, dict)]
            candidates.extend(reversed(rows))
        for candidate in candidates:
            if str(candidate.get("status") or "") != "completed":
                continue
            if str(candidate.get("replay_fingerprint") or "") != str(replay_fingerprint):
                continue
            artifact_path_raw = candidate.get("artifact_path")
            if not artifact_path_raw:
                continue
            artifact_path = Path(str(artifact_path_raw))
            if not artifact_path.exists() or not artifact_path.is_file():
                continue
            try:
                report = json.loads(artifact_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if str(report.get("status") or "") != "completed":
                continue
            if str(report.get("replay_fingerprint") or "") != str(replay_fingerprint):
                continue
            report["session_id"] = session.session_id
            report["artifact_path"] = str(artifact_path)
            report["reused_completed_replay_artifact"] = True
            report["cache_metadata"] = {
                "status": "hit",
                "cache_kind": "completed_replay_sweep_fingerprint",
                "artifact_path": str(artifact_path),
                "replay_fingerprint": replay_fingerprint,
                "retry_guidance": "transport_timeout_safe_to_inspect_artifact_before_retry",
            }
            report["summary"] = (
                f"{report.get('summary', '').strip()} "
                "Reused completed replay artifact for matching fingerprint."
            ).strip()
            return self._replay_response(report, response_mode)
        return None

    def _run_round3_replay_batch_for_labels(self, payload: Dict[str, Any], labels: List[str]) -> Dict[str, Any]:
        session, candidate_preflight, specs, missing = self._replay_specs_for_labels(
            payload,
            labels,
            source_context="round3_replay_candidate_labels",
        )
        batch_id = uuid4().hex[:10]
        reports: List[Dict[str, Any]] = []
        response_mode = str(payload.get("response_mode") or "compact")
        child_payload = {key: value for key, value in payload.items() if key not in {"candidate_labels", "candidate_path"}}
        replay_fingerprint = self._replay_sweep_fingerprint("round3", [label for label, _ in specs], payload)
        cached = self._completed_replay_sweep_for_fingerprint(
            session,
            snapshot_key="round3_replay_candidates",
            replay_fingerprint=replay_fingerprint,
            response_mode=response_mode,
        )
        if cached is not None:
            return cached
        summary_path: Optional[Path] = None
        report = {
            "batch_kind": "round3_replay_candidate_sweep",
            "batch_id": batch_id,
            "status": "running",
            "candidate_labels": [label for label, _ in specs],
            "candidate_count": len(specs),
            "candidate_preflight": candidate_preflight,
            "missing_candidate_labels": missing,
            "candidate_reports": reports,
            "best_candidate": None,
            "candidate_metric_summaries": [],
            "pass_count": 0,
            "response_mode": response_mode,
            "replay_fingerprint": replay_fingerprint,
            "summary": f"Round 3 replay sweeping {len(specs)} candidate labels.",
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            artifact_dir = self.store.artifact_dir(session.session_id)
            summary_path = artifact_dir / f"round3_replay_candidate_sweep_{batch_id}.json"
            self.store.write_json_atomic(summary_path, report)
            self._persist_replay_sweep_progress(
                session_id=session.session_id,
                snapshot_key="round3_replay_candidates",
                batch_kind="round3_replay_candidate_sweep",
                artifact_path=summary_path,
                report=report,
                status="running",
            )
        for index, (label, spec) in enumerate(specs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round3_replay",
                summary=f"Round 3 replay candidate {index}/{len(specs)}: {label}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_3",
                    "candidate_index": index,
                    "candidate_count": len(specs),
                    "completed_candidate_count": len(reports),
                    "latest_candidate_label": label,
                },
                operation_id=payload.get("_operation_id"),
            )
            report = self.run_round3_replay_batch(
                {
                    **child_payload,
                    "candidate_path": spec.path,
                    "candidate_label": label,
                    "response_mode": "compact",
                }
            )
            reports.append(report)
            pass_count = sum(1 for item in reports if bool(item.get("gate", {}).get("pass")))
            best = max(reports, key=self._replay_candidate_sort_key) if reports else None
            candidate_metric_summaries = self._replay_candidate_metric_summaries(reports)
            report = {
                "batch_kind": "round3_replay_candidate_sweep",
                "batch_id": batch_id,
                "status": "running",
                "candidate_labels": [label for label, _ in specs],
                "candidate_count": len(specs),
                "completed_candidate_count": len(reports),
                "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
                "candidate_preflight": candidate_preflight,
                "missing_candidate_labels": missing,
                "candidate_reports": reports,
                "best_candidate": self._replay_response(best, "artifact_only") if best else None,
                "candidate_metric_summaries": candidate_metric_summaries,
                "pass_count": pass_count,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "summary": f"Round 3 replay swept {len(reports)}/{len(specs)} candidate labels; pass_count={pass_count}.",
                "generated_at": utc_now_iso(),
            }
            if summary_path is not None:
                self.store.write_json_atomic(summary_path, report)
                self._persist_replay_sweep_progress(
                    session_id=session.session_id if session is not None else None,
                    snapshot_key="round3_replay_candidates",
                    batch_kind="round3_replay_candidate_sweep",
                    artifact_path=summary_path,
                    report=report,
                    status="running" if len(reports) < len(specs) else "completed",
                )
        best = max(reports, key=self._replay_candidate_sort_key) if reports else None
        pass_count = sum(1 for report in reports if bool(report.get("gate", {}).get("pass")))
        candidate_metric_summaries = self._replay_candidate_metric_summaries(reports)
        report = {
            "batch_kind": "round3_replay_candidate_sweep",
            "batch_id": batch_id,
            "status": "completed",
            "candidate_labels": [label for label, _ in specs],
            "candidate_count": len(reports),
            "completed_candidate_count": len(reports),
            "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
            "candidate_preflight": candidate_preflight,
            "missing_candidate_labels": missing,
            "candidate_reports": reports,
            "best_candidate": self._replay_response(best, "artifact_only") if best else None,
            "candidate_metric_summaries": candidate_metric_summaries,
            "pass_count": pass_count,
            "response_mode": response_mode,
            "replay_fingerprint": replay_fingerprint,
            "summary": f"Round 3 replay swept {len(reports)} candidate labels; pass_count={pass_count}.",
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            if summary_path is None:
                artifact_dir = self.store.artifact_dir(session.session_id)
                summary_path = artifact_dir / f"round3_replay_candidate_sweep_{batch_id}.json"
            self.store.write_json_atomic(summary_path, report)
            session = self.store.load(session.session_id)
            session.evidence_snapshots["round3_replay_candidates"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"round3_replay_candidates": str(summary_path)},
                "status": "completed",
                "candidate_labels": report["candidate_labels"],
                "candidate_count": len(reports),
                "completed_candidate_labels": report["completed_candidate_labels"],
                "completed_candidate_count": len(reports),
                "pass_count": pass_count,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "best_candidate": report["best_candidate"],
                "candidate_metric_summaries": candidate_metric_summaries,
                "summary": report["summary"],
                "generated_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round3_replay_candidates",
                {"round3_replay_candidates": str(summary_path)},
                artifact_type="round3_replay_candidate_sweep",
                source="fresh_replay",
            )
            self._upsert_replay_metrics_index(
                session,
                self._replay_metrics_row_from_snapshot(
                    session.evidence_snapshots["round3_replay_candidates"],
                    batch_kind="round3_replay_candidate_sweep",
                ),
            )
            if best is not None:
                session.evidence_snapshots["round3_replay_batch"] = {
                    "artifact_path": best.get("artifact_path"),
                    "artifact_paths": {"round3_replay_batch": best.get("artifact_path")},
                    "candidate_label": best.get("candidate_label"),
                    "candidate_path": best.get("candidate_path"),
                    "batch_id": best.get("batch_id"),
                    "gate": best.get("gate", {}),
                    "response_mode": "compact",
                    "summary": best.get("summary"),
                    "generated_at": utc_now_iso(),
                }
            self._update_session_metrics(session)
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def _run_round4_replay_batch_for_labels(self, payload: Dict[str, Any], labels: List[str]) -> Dict[str, Any]:
        session, candidate_preflight, specs, missing = self._replay_specs_for_labels(
            payload,
            labels,
            source_context="round4_replay_candidate_labels",
        )
        batch_id = uuid4().hex[:10]
        reports: List[Dict[str, Any]] = []
        response_mode = str(payload.get("response_mode") or "compact")
        child_payload = {key: value for key, value in payload.items() if key not in {"candidate_labels", "candidate_path"}}
        replay_fingerprint = self._replay_sweep_fingerprint("round4", [label for label, _ in specs], {**payload, "deep_pair_proxy_fills": False})
        cached = self._completed_replay_sweep_for_fingerprint(
            session,
            snapshot_key="round4_replay_candidates",
            replay_fingerprint=replay_fingerprint,
            response_mode=response_mode,
        )
        if cached is not None:
            return cached
        summary_path: Optional[Path] = None
        report = {
            "batch_kind": "round4_replay_candidate_sweep",
            "batch_id": batch_id,
            "status": "running",
            "candidate_labels": [label for label, _ in specs],
            "candidate_count": len(specs),
            "candidate_preflight": candidate_preflight,
            "missing_candidate_labels": missing,
            "candidate_reports": reports,
            "best_candidate": None,
            "candidate_metric_summaries": [],
            "pass_count": 0,
            "response_mode": response_mode,
            "replay_fingerprint": replay_fingerprint,
            "summary": f"Round 4 replay sweeping {len(specs)} candidate labels.",
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            artifact_dir = self.store.artifact_dir(session.session_id)
            summary_path = artifact_dir / f"round4_replay_candidate_sweep_{batch_id}.json"
            self.store.write_json_atomic(summary_path, report)
            self._persist_replay_sweep_progress(
                session_id=session.session_id,
                snapshot_key="round4_replay_candidates",
                batch_kind="round4_replay_candidate_sweep",
                artifact_path=summary_path,
                report=report,
                status="running",
            )
        for index, (label, spec) in enumerate(specs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round4_replay",
                summary=f"Round 4 replay candidate {index}/{len(specs)}: {label}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_4",
                    "candidate_index": index,
                    "candidate_count": len(specs),
                    "completed_candidate_count": len(reports),
                    "latest_candidate_label": label,
                },
                operation_id=payload.get("_operation_id"),
            )
            report = self.run_round4_replay_batch(
                {
                    **child_payload,
                    "candidate_path": spec.path,
                    "candidate_label": label,
                    "deep_pair_proxy_fills": False,
                    "response_mode": "compact",
                }
            )
            reports.append(report)
            pass_count = sum(1 for item in reports if bool(item.get("gate", {}).get("pass")))
            best = max(reports, key=self._replay_candidate_sort_key) if reports else None
            candidate_metric_summaries = self._replay_candidate_metric_summaries(reports)
            report = {
                "batch_kind": "round4_replay_candidate_sweep",
                "batch_id": batch_id,
                "status": "running",
                "candidate_labels": [label for label, _ in specs],
                "candidate_count": len(specs),
                "completed_candidate_count": len(reports),
                "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
                "candidate_preflight": candidate_preflight,
                "missing_candidate_labels": missing,
                "candidate_reports": reports,
                "best_candidate": self._replay_response(best, "artifact_only") if best else None,
                "candidate_metric_summaries": candidate_metric_summaries,
                "pass_count": pass_count,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "summary": f"Round 4 replay swept {len(reports)}/{len(specs)} candidate labels; pass_count={pass_count}.",
                "generated_at": utc_now_iso(),
            }
            if summary_path is not None:
                self.store.write_json_atomic(summary_path, report)
                self._persist_replay_sweep_progress(
                    session_id=session.session_id if session is not None else None,
                    snapshot_key="round4_replay_candidates",
                    batch_kind="round4_replay_candidate_sweep",
                    artifact_path=summary_path,
                    report=report,
                    status="running" if len(reports) < len(specs) else "completed",
                )
        best = max(reports, key=self._replay_candidate_sort_key) if reports else None
        pass_count = sum(1 for report in reports if bool(report.get("gate", {}).get("pass")))
        candidate_metric_summaries = self._replay_candidate_metric_summaries(reports)
        report = {
            "batch_kind": "round4_replay_candidate_sweep",
            "batch_id": batch_id,
            "status": "completed",
            "candidate_labels": [label for label, _ in specs],
            "candidate_count": len(reports),
            "completed_candidate_count": len(reports),
            "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
            "candidate_preflight": candidate_preflight,
            "missing_candidate_labels": missing,
            "candidate_reports": reports,
            "best_candidate": self._replay_response(best, "artifact_only") if best else None,
            "candidate_metric_summaries": candidate_metric_summaries,
            "pass_count": pass_count,
            "response_mode": response_mode,
            "replay_fingerprint": replay_fingerprint,
            "summary": f"Round 4 replay swept {len(reports)} candidate labels; pass_count={pass_count}.",
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            if summary_path is None:
                artifact_dir = self.store.artifact_dir(session.session_id)
                summary_path = artifact_dir / f"round4_replay_candidate_sweep_{batch_id}.json"
            self.store.write_json_atomic(summary_path, report)
            session = self.store.load(session.session_id)
            session.evidence_snapshots["round4_replay_candidates"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"round4_replay_candidates": str(summary_path)},
                "status": "completed",
                "candidate_labels": report["candidate_labels"],
                "candidate_count": len(reports),
                "completed_candidate_labels": report["completed_candidate_labels"],
                "completed_candidate_count": len(reports),
                "pass_count": pass_count,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "best_candidate": report["best_candidate"],
                "candidate_metric_summaries": candidate_metric_summaries,
                "summary": report["summary"],
                "generated_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round4_replay_candidates",
                {"round4_replay_candidates": str(summary_path)},
                artifact_type="round4_replay_candidate_sweep",
                source="fresh_replay",
            )
            self._upsert_replay_metrics_index(
                session,
                self._replay_metrics_row_from_snapshot(
                    session.evidence_snapshots["round4_replay_candidates"],
                    batch_kind="round4_replay_candidate_sweep",
                ),
            )
            if best is not None:
                session.evidence_snapshots["round4_replay_batch"] = {
                    "artifact_path": best.get("artifact_path"),
                    "artifact_paths": {"round4_replay_batch": best.get("artifact_path")},
                    "candidate_label": best.get("candidate_label"),
                    "candidate_path": best.get("candidate_path"),
                    "batch_id": best.get("batch_id"),
                    "gate": best.get("gate", {}),
                    "counterparty_context": best.get("counterparty_context", {}),
                    "response_mode": "compact",
                    "summary": best.get("summary"),
                    "generated_at": utc_now_iso(),
                }
            self._update_session_metrics(session)
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def run_round3_replay_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run Round 3 replay gates for labels or one explicit candidate path."""
        candidate_labels = self._resolve_candidate_label_inputs(payload.get("candidate_labels", []))
        if candidate_labels:
            return self._run_round3_replay_batch_for_labels(payload, candidate_labels)
        candidate_path = self._explicit_replay_candidate_path(payload, replay_round="Round 3")
        if not candidate_path.exists():
            raise FileNotFoundError(f"Missing Round 3 candidate: {candidate_path}")
        candidate_label = str(payload.get("candidate_label") or self._candidate_label_for_replay_path(candidate_path))
        candidate_preflight = dict(preflight_candidate_path(candidate_path))
        if candidate_preflight.get("status") != "pass":
            raise ValueError(
                "Round 3 replay candidate failed preflight: "
                + json.dumps(candidate_preflight.get("failures", []), sort_keys=True)
            )
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        trader_data_threshold = self._trader_data_internal_safety_threshold(payload, session)
        artifact_dir = self.store.artifact_dir(session.session_id) if session is not None else ROOT / "tasks" / "generated" / "round3_mcp"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        days = [int(item) for item in payload.get("days", [0, 1, 2])]
        queue_shares = [float(item) for item in payload.get("queue_shares", [0.10, 0.25, 0.50])]
        include_taker = bool(payload.get("include_taker", True))
        include_day2_q25 = bool(payload.get("include_day2_q25", True))
        timestamp_max = int(payload.get("timestamp_max") or ROUND3_OFFICIAL_HORIZON_TIMESTAMP)
        timeout_seconds = float(payload.get("timeout_seconds") or (self._command_timeout(session) if session is not None else 300.0))

        runs: List[Dict[str, Any]] = []
        configs: List[Dict[str, Any]] = []
        if include_taker:
            configs.append({"name": "taker", "passive": False, "queue_share": None, "days": days})
        for share in queue_shares:
            configs.append({"name": f"q{int(round(share * 100))}", "passive": True, "queue_share": share, "days": days})
        if include_day2_q25:
            configs.append({"name": "day2_q25", "passive": True, "queue_share": 0.25, "days": [2]})

        batch_id = uuid4().hex[:10]
        response_mode = str(payload.get("response_mode") or "full")
        for config_index, config in enumerate(configs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round3_replay_run",
                summary=f"Round 3 replay {candidate_label} config {config_index}/{len(configs)}: {config['name']}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_3",
                    "candidate_label": candidate_label,
                    "config_index": config_index,
                    "config_count": len(configs),
                    "completed_config_count": len(runs),
                    "latest_config": config["name"],
                },
                operation_id=payload.get("_operation_id"),
            )
            output_path = artifact_dir / f"round3_replay_{candidate_path.stem}_{config['name']}_{batch_id}.json"
            command = [
                sys.executable,
                str(SCRIPTS / "round3_replay.py"),
                "--candidate",
                str(candidate_path),
                "--days",
                *[str(day) for day in config["days"]],
                "--timestamp-max",
                str(timestamp_max),
                "--output",
                str(output_path),
            ]
            if config["passive"]:
                command.extend(["--passive", "--queue-share", str(config["queue_share"])])
            self._run_command(command, timeout_seconds=timeout_seconds)
            payload_out = json.loads(output_path.read_text())
            runs.append(
                {
                    "name": config["name"],
                    "artifact_path": str(output_path),
                    "command": command,
                    "aggregate": payload_out.get("aggregate", {}),
                    "order_intent_summary": payload_out.get("aggregate", {}).get("order_intent_summary", {}),
                    "days": config["days"],
                    "passive": config["passive"],
                    "queue_share": config["queue_share"],
                    "timestamp_max": timestamp_max,
                }
            )
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round3_replay_run",
                summary=f"Round 3 replay {candidate_label} completed config {config_index}/{len(configs)}: {config['name']}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_3",
                    "candidate_label": candidate_label,
                    "config_index": config_index,
                    "config_count": len(configs),
                    "completed_config_count": len(runs),
                    "latest_config": config["name"],
                },
                operation_id=payload.get("_operation_id"),
            )

        gate = self._round3_replay_gate(runs, trader_data_internal_safety_threshold=trader_data_threshold)
        report_runs = [self._round3_compact_replay_run(run) for run in runs]
        report = {
            "candidate_label": candidate_label,
            "candidate_path": str(candidate_path),
            "candidate_preflight": candidate_preflight,
            "batch_id": batch_id,
            "trader_data_internal_safety_threshold": trader_data_threshold,
            "runs": report_runs,
            "gate": gate,
            "response_mode": response_mode,
            "summary": self._round3_replay_summary(runs, gate),
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            summary_path = artifact_dir / f"round3_replay_batch_{batch_id}.json"
            summary_path.write_text(json.dumps(report, indent=2, sort_keys=True))
            session.evidence_snapshots["round3_replay_batch"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"round3_replay_batch": str(summary_path)},
                "candidate_label": candidate_label,
                "candidate_path": str(candidate_path),
                "candidate_preflight": candidate_preflight,
                "batch_id": batch_id,
                "gate": gate,
                "response_mode": response_mode,
                "summary": report["summary"],
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round3_replay_batch",
                {"round3_replay_batch": str(summary_path)},
                artifact_type="round3_replay_batch",
                source="fresh_evaluation",
            )
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def run_round4_replay_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        candidate_labels = self._resolve_candidate_label_inputs(payload.get("candidate_labels", []))
        if candidate_labels:
            return self._run_round4_replay_batch_for_labels(payload, candidate_labels)
        candidate_path = self._explicit_replay_candidate_path(payload, replay_round="Round 4")
        if not candidate_path.exists():
            raise FileNotFoundError(f"Missing Round 4 candidate: {candidate_path}")
        candidate_label = str(payload.get("candidate_label") or self._candidate_label_for_replay_path(candidate_path))
        candidate_preflight = dict(preflight_candidate_path(candidate_path))
        if candidate_preflight.get("status") != "pass":
            raise ValueError(
                "Round 4 replay candidate failed preflight: "
                + json.dumps(candidate_preflight.get("failures", []), sort_keys=True)
            )
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        trader_data_threshold = self._trader_data_internal_safety_threshold(payload, session)
        artifact_dir = self.store.artifact_dir(session.session_id) if session is not None else ROOT / "tasks" / "generated" / "round4_mcp"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        days = [int(item) for item in payload.get("days", [1, 2, 3])]
        queue_shares = [float(item) for item in payload.get("queue_shares", [0.0, 0.25, 0.50])]
        include_taker = bool(payload.get("include_taker", True))
        include_day3_q25 = bool(payload.get("include_day3_q25", True))
        timestamp_max = int(payload.get("timestamp_max") or ROUND4_OFFICIAL_HORIZON_TIMESTAMP)
        market_trade_lag = int(payload.get("market_trade_lag") or 1)
        deep_pair_proxy_fills = bool(payload.get("deep_pair_proxy_fills", False))
        timeout_seconds = float(payload.get("timeout_seconds") or (self._command_timeout(session) if session is not None else 300.0))

        runs: List[Dict[str, Any]] = []
        configs: List[Dict[str, Any]] = []
        if include_taker:
            configs.append({"name": "taker", "passive": False, "queue_share": None, "days": days})
        for share in queue_shares:
            configs.append({"name": f"q{int(round(share * 100))}", "passive": True, "queue_share": share, "days": days})
        if include_day3_q25:
            configs.append({"name": "day3_q25", "passive": True, "queue_share": 0.25, "days": [3]})

        batch_id = uuid4().hex[:10]
        response_mode = str(payload.get("response_mode") or "full")
        for config_index, config in enumerate(configs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round4_replay_run",
                summary=f"Round 4 replay {candidate_label} config {config_index}/{len(configs)}: {config['name']}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_4",
                    "candidate_label": candidate_label,
                    "config_index": config_index,
                    "config_count": len(configs),
                    "completed_config_count": len(runs),
                    "latest_config": config["name"],
                },
                operation_id=payload.get("_operation_id"),
            )
            output_path = artifact_dir / f"round4_replay_{candidate_path.stem}_{config['name']}_{batch_id}.json"
            command = [
                sys.executable,
                str(SCRIPTS / "round4_replay.py"),
                "--candidate",
                str(candidate_path),
                "--days",
                *[str(day) for day in config["days"]],
                "--timestamp-max",
                str(timestamp_max),
                "--market-trade-lag",
                str(market_trade_lag),
                "--output",
                str(output_path),
            ]
            if config["passive"]:
                command.extend(["--passive", "--queue-share", str(config["queue_share"])])
            if deep_pair_proxy_fills:
                command.append("--deep-pair-proxy-fills")
            self._run_command(command, timeout_seconds=timeout_seconds)
            payload_out = json.loads(output_path.read_text())
            runs.append(
                {
                    "name": config["name"],
                    "artifact_path": str(output_path),
                    "command": command,
                    "aggregate": payload_out.get("aggregate", {}),
                    "order_intent_summary": payload_out.get("aggregate", {}).get("order_intent_summary", {}),
                    "days": config["days"],
                    "passive": config["passive"],
                    "queue_share": config["queue_share"],
                    "timestamp_max": timestamp_max,
                    "market_trade_lag": market_trade_lag,
                    "deep_pair_proxy_fills": deep_pair_proxy_fills,
                }
            )
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round4_replay_run",
                summary=f"Round 4 replay {candidate_label} completed config {config_index}/{len(configs)}: {config['name']}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_4",
                    "candidate_label": candidate_label,
                    "config_index": config_index,
                    "config_count": len(configs),
                    "completed_config_count": len(runs),
                    "latest_config": config["name"],
                },
                operation_id=payload.get("_operation_id"),
            )

        counterparty_context = self._round4_counterparty_context()
        official_fill_posterior = None
        if session is not None:
            official_record = session.evidence_snapshots.get("official_records", {}).get(candidate_label)
            if isinstance(official_record, dict) and isinstance(official_record.get("official_fill_posterior"), dict):
                official_fill_posterior = official_record.get("official_fill_posterior")
        gate = self._round4_replay_gate(
            runs,
            counterparty_context,
            market_trade_lag=market_trade_lag,
            deep_pair_proxy_fills=deep_pair_proxy_fills,
            trader_data_internal_safety_threshold=trader_data_threshold,
            official_fill_posterior=official_fill_posterior,
        )
        report_runs = [self._round3_compact_replay_run(run) for run in runs]
        report = {
            "candidate_label": candidate_label,
            "candidate_path": str(candidate_path),
            "candidate_preflight": candidate_preflight,
            "batch_id": batch_id,
            "trader_data_internal_safety_threshold": trader_data_threshold,
            "runs": report_runs,
            "gate": gate,
            "counterparty_context": counterparty_context,
            "response_mode": response_mode,
            "summary": self._round4_replay_summary(runs, gate),
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            summary_path = artifact_dir / f"round4_replay_batch_{batch_id}.json"
            summary_path.write_text(json.dumps(report, indent=2, sort_keys=True))
            session.evidence_snapshots["round4_replay_batch"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"round4_replay_batch": str(summary_path)},
                "candidate_label": candidate_label,
                "candidate_path": str(candidate_path),
                "candidate_preflight": candidate_preflight,
                "batch_id": batch_id,
                "gate": gate,
                "counterparty_context": counterparty_context,
                "response_mode": response_mode,
                "summary": report["summary"],
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round4_replay_batch",
                {"round4_replay_batch": str(summary_path)},
                artifact_type="round4_replay_batch",
                source="fresh_evaluation",
            )
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def _round5_order_intent_overview(self, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_product: Dict[str, Dict[str, Any]] = {}
        by_likelihood: Dict[str, Dict[str, Any]] = {}
        totals: Dict[str, float] = {
            "orders": 0.0,
            "submitted_qty": 0.0,
            "replay_filled_qty": 0.0,
            "simulated_marketable_qty": 0.0,
            "simulated_passive_submitted_qty": 0.0,
            "simulated_passive_filled_qty": 0.0,
        }

        def merge_numeric(target: Dict[str, Any], source: Dict[str, Any], keys: List[str]) -> None:
            for key in keys:
                try:
                    target[key] = float(target.get(key, 0.0) or 0.0) + float(source.get(key, 0.0) or 0.0)
                except (TypeError, ValueError):
                    target[key] = float(target.get(key, 0.0) or 0.0)

        for run in runs:
            aggregate = run.get("aggregate", {}) if isinstance(run.get("aggregate"), dict) else {}
            intent = aggregate.get("order_intent_summary")
            if not isinstance(intent, dict):
                intent = run.get("order_intent_summary", {})
            if not isinstance(intent, dict):
                continue
            for key, value in (intent.get("totals", {}) if isinstance(intent.get("totals"), dict) else {}).items():
                if key in totals:
                    try:
                        totals[key] += float(value or 0.0)
                    except (TypeError, ValueError):
                        pass
            for product, bucket in (intent.get("by_product", {}) if isinstance(intent.get("by_product"), dict) else {}).items():
                if not isinstance(bucket, dict):
                    continue
                target = by_product.setdefault(
                    str(product),
                    {
                        "orders": 0.0,
                        "submitted_qty": 0.0,
                        "replay_filled_qty": 0.0,
                        "simulated_marketable_qty": 0.0,
                        "simulated_passive_submitted_qty": 0.0,
                        "simulated_passive_filled_qty": 0.0,
                        "official_submitted_qty": 0.0,
                        "official_filled_qty": 0.0,
                        "official_denominator_proven": False,
                    },
                )
                merge_numeric(
                    target,
                    bucket,
                    [
                        "orders",
                        "submitted_qty",
                        "replay_filled_qty",
                        "simulated_marketable_qty",
                        "simulated_passive_submitted_qty",
                        "simulated_passive_filled_qty",
                        "official_submitted_qty",
                        "official_filled_qty",
                    ],
                )
            for likelihood, bucket in (
                intent.get("by_likelihood", {}) if isinstance(intent.get("by_likelihood"), dict) else {}
            ).items():
                if not isinstance(bucket, dict):
                    continue
                target = by_likelihood.setdefault(
                    str(likelihood),
                    {
                        "orders": 0.0,
                        "submitted_qty": 0.0,
                        "replay_filled_qty": 0.0,
                        "official_denominator_proven": False,
                    },
                )
                merge_numeric(target, bucket, ["orders", "submitted_qty", "replay_filled_qty"])

        for bucket in by_likelihood.values():
            submitted_qty = float(bucket.get("submitted_qty", 0.0) or 0.0)
            bucket["replay_fill_ratio"] = (
                float(bucket.get("replay_filled_qty", 0.0) or 0.0) / submitted_qty if submitted_qty else 0.0
            )
        return {
            "calibration_source": "round5_replay_simulation",
            "official_denominator_available": False,
            "official_denominator_reason": (
                "ROUND_5 official logs do not expose a submitted-order denominator tape; "
                "hidden queue posterior calibration must use only proven official denominators."
            ),
            "proven_denominators": {
                "available": False,
                "submitted_qty": 0.0,
                "filled_qty": 0.0,
                "by_product": {},
                "by_likelihood": {},
            },
            "active_product_count": len(by_product),
            "totals": totals,
            "by_product": by_product,
            "by_likelihood": by_likelihood,
        }

    def _round5_replay_gate(
        self,
        runs: List[Dict[str, Any]],
        *,
        trader_data_internal_safety_threshold: Optional[int] = None,
    ) -> Dict[str, Any]:
        trader_data_threshold = int(
            trader_data_internal_safety_threshold
            if trader_data_internal_safety_threshold is not None
            else self._trader_data_internal_safety_threshold()
        )
        by_name = {str(run.get("name")): run.get("aggregate", {}) for run in runs}
        max_trader_data_len = max(
            (int(run.get("aggregate", {}).get("max_trader_data_len", 0) or 0) for run in runs),
            default=0,
        )
        q25 = by_name.get("q25", {})
        day4 = by_name.get("day4_q25", {})
        product_holdout = self._algorithm_experiment_product_holdout_gate(
            [
                {
                    "round": "ROUND_5",
                    "split": "holdout",
                    "product_pnl": day4.get("product_pnl", {}),
                    "product_max_drawdown": day4.get("product_max_drawdown", {}),
                    "max_abs_position": day4.get("max_abs_position", {}),
                    "fill_qty": day4.get("fill_qty", {}),
                    "end_position": day4.get("end_position", {}),
                    "end_position_abs_sum": day4.get("end_position_abs_sum", {}),
                    "end_position_day_count": day4.get("end_position_day_count", {}),
                }
            ]
        ) if day4 else {"gate_kind": "per_round_product_holdout_v1", "pass": False, "holdout_run_count": 0}
        official_short_horizon = all(
            int(run.get("timestamp_max") or ROUND5_FULL_HORIZON_TIMESTAMP) <= ROUND5_OFFICIAL_HORIZON_TIMESTAMP
            for run in runs
        )
        order_intent_overview = self._round5_order_intent_overview(runs)
        fill_posterior_blocker = {
            "available": False,
            "pass": False,
            "promotion_blocker": True,
            "blocker": "round5_official_fill_posterior_unavailable",
            "reason": "ROUND_5 official logs currently expose no submitted-order denominator tape; passive hidden-taker proof remains disabled.",
            "order_intent_overview": order_intent_overview,
        }
        checks = {
            "limit_violations_zero": all(float(run.get("aggregate", {}).get("limit_violations", 0.0)) == 0.0 for run in runs),
            "trader_data_len_ok": max_trader_data_len < trader_data_threshold,
            "day4_product_holdout_ok": bool(product_holdout.get("pass")),
        }
        if q25:
            checks["q25_nonnegative"] = float(q25.get("final_total_pnl", 0.0) or 0.0) >= 0.0
            checks["q25_drawdown_ok"] = float(q25.get("max_day_drawdown", 0.0) or 0.0) <= 40000.0
        if day4:
            checks["day4_nonnegative"] = float(day4.get("final_total_pnl", 0.0) or 0.0) >= 0.0
            checks["day4_drawdown_ok"] = float(day4.get("max_day_drawdown", 0.0) or 0.0) <= 40000.0
        return {
            "checks": checks,
            "pass": all(checks.values()),
            "hard_safety_pass": all(checks.values()),
            **self._trader_data_gate_metadata(trader_data_threshold),
            "max_trader_data_len": max_trader_data_len,
            "risk_adjusted": {
                name: {
                    "final_total_pnl": float(aggregate.get("final_total_pnl", 0.0) or 0.0),
                    "max_day_drawdown": float(aggregate.get("max_day_drawdown", 0.0) or 0.0),
                    "sharpe_proxy": float(aggregate.get("sharpe_proxy", 0.0) or 0.0),
                    "sortino_proxy": float(aggregate.get("sortino_proxy", 0.0) or 0.0),
                }
                for name, aggregate in by_name.items()
            },
            "per_round_product_holdout": product_holdout,
            "official_short_horizon": official_short_horizon,
            "order_intent_overview": order_intent_overview,
            "official_fill_posterior": fill_posterior_blocker,
            "promotion_blockers": [fill_posterior_blocker["blocker"]],
            "promotion_ready": False,
        }

    def _round5_replay_summary(self, runs: List[Dict[str, Any]], gate: Dict[str, Any]) -> str:
        parts = []
        for run in runs:
            aggregate = run.get("aggregate", {})
            parts.append(
                f"{run.get('name')}: pnl={float(aggregate.get('final_total_pnl', 0.0)):.1f}, "
                f"dd={float(aggregate.get('max_day_drawdown', 0.0)):.1f}, "
                f"sh={float(aggregate.get('sharpe_proxy', 0.0)):.4f}, "
                f"so={float(aggregate.get('sortino_proxy', 0.0)):.4f}"
            )
        return f"Round 5 replay batch {'PASS' if gate.get('pass') else 'FAIL'}; " + "; ".join(parts)

    def _run_round5_replay_batch_for_labels(self, payload: Dict[str, Any], labels: List[str]) -> Dict[str, Any]:
        session, candidate_preflight, specs, missing = self._replay_specs_for_labels(
            payload,
            labels,
            source_context="round5_replay_candidate_labels",
        )
        batch_id = uuid4().hex[:10]
        response_mode = str(payload.get("response_mode") or "compact")
        child_payload = {key: value for key, value in payload.items() if key not in {"candidate_labels", "candidate_path"}}
        replay_fingerprint = self._replay_sweep_fingerprint("round5", [label for label, _ in specs], payload)
        cached = self._completed_replay_sweep_for_fingerprint(
            session,
            snapshot_key="round5_replay_candidates",
            replay_fingerprint=replay_fingerprint,
            response_mode=response_mode,
        )
        if cached is not None:
            return cached
        reports = []
        summary_path: Optional[Path] = None
        if session is not None:
            artifact_dir = self.store.artifact_dir(session.session_id)
            summary_path = artifact_dir / f"round5_replay_candidate_sweep_{batch_id}.json"
            report = {
                "batch_kind": "round5_replay_candidate_sweep",
                "batch_id": batch_id,
                "status": "running",
                "candidate_labels": [label for label, _ in specs],
                "candidate_count": len(specs),
                "candidate_preflight": candidate_preflight,
                "missing_candidate_labels": missing,
                "candidate_reports": reports,
                "best_candidate": None,
                "candidate_metric_summaries": [],
                "pass_count": 0,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "summary": f"Round 5 replay sweeping {len(specs)} candidate labels.",
                "generated_at": utc_now_iso(),
            }
            self.store.write_json_atomic(summary_path, report)
            self._persist_replay_sweep_progress(
                session_id=session.session_id,
                snapshot_key="round5_replay_candidates",
                batch_kind="round5_replay_candidate_sweep",
                artifact_path=summary_path,
                report=report,
                status="running",
            )
        for index, (label, spec) in enumerate(specs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round5_replay",
                summary=f"Round 5 replay candidate {index}/{len(specs)}: {label}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_5",
                    "candidate_index": index,
                    "candidate_count": len(specs),
                    "completed_candidate_count": len(reports),
                    "latest_candidate_label": label,
                },
                operation_id=payload.get("_operation_id"),
            )
            reports.append(
                self.run_round5_replay_batch(
                    {
                        **child_payload,
                        "candidate_path": spec.path,
                        "candidate_label": label,
                        "response_mode": "compact",
                    }
                )
            )
            pass_count = sum(1 for item in reports if bool(item.get("gate", {}).get("pass")))
            best = max(reports, key=self._replay_candidate_sort_key) if reports else None
            candidate_metric_summaries = self._replay_candidate_metric_summaries(reports)
            report = {
                "batch_kind": "round5_replay_candidate_sweep",
                "batch_id": batch_id,
                "status": "running",
                "candidate_labels": [label for label, _ in specs],
                "candidate_count": len(specs),
                "completed_candidate_count": len(reports),
                "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
                "candidate_preflight": candidate_preflight,
                "missing_candidate_labels": missing,
                "candidate_reports": reports,
                "best_candidate": self._replay_response(best, "artifact_only") if best else None,
                "candidate_metric_summaries": candidate_metric_summaries,
                "pass_count": pass_count,
                "response_mode": response_mode,
                "replay_fingerprint": replay_fingerprint,
                "summary": f"Round 5 replay swept {len(reports)}/{len(specs)} candidate labels; pass_count={pass_count}.",
                "generated_at": utc_now_iso(),
            }
            if summary_path is not None:
                self.store.write_json_atomic(summary_path, report)
                self._persist_replay_sweep_progress(
                    session_id=session.session_id if session is not None else None,
                    snapshot_key="round5_replay_candidates",
                    batch_kind="round5_replay_candidate_sweep",
                    artifact_path=summary_path,
                    report=report,
                    status="running" if len(reports) < len(specs) else "completed",
                )
        best = max(reports, key=self._replay_candidate_sort_key) if reports else None
        pass_count = sum(1 for report in reports if bool(report.get("gate", {}).get("pass")))
        metric_summaries = self._replay_candidate_metric_summaries(reports)
        report = {
            "batch_kind": "round5_replay_candidate_sweep",
            "batch_id": batch_id,
            "status": "completed",
            "candidate_labels": [label for label, _ in specs],
            "candidate_count": len(reports),
            "completed_candidate_count": len(reports),
            "completed_candidate_labels": [str(item.get("candidate_label")) for item in reports if item.get("candidate_label")],
            "candidate_preflight": candidate_preflight,
            "missing_candidate_labels": missing,
            "candidate_reports": reports,
            "best_candidate": self._replay_response(best, "artifact_only") if best else None,
            "candidate_metric_summaries": metric_summaries,
            "pass_count": pass_count,
            "response_mode": response_mode,
            "replay_fingerprint": replay_fingerprint,
            "summary": f"Round 5 replay swept {len(reports)} candidate labels; pass_count={pass_count}.",
            "generated_at": utc_now_iso(),
        }
        if session is not None and summary_path is not None:
            self.store.write_json_atomic(summary_path, report)
            self._persist_replay_sweep_progress(
                session_id=session.session_id,
                snapshot_key="round5_replay_candidates",
                batch_kind="round5_replay_candidate_sweep",
                artifact_path=summary_path,
                report=report,
                status="completed",
            )
            session = self.store.load(session.session_id)
            if best is not None:
                session.evidence_snapshots["round5_replay_batch"] = {
                    "artifact_path": best.get("artifact_path"),
                    "artifact_paths": {"round5_replay_batch": best.get("artifact_path")},
                    "candidate_label": best.get("candidate_label"),
                    "candidate_path": best.get("candidate_path"),
                    "batch_id": best.get("batch_id"),
                    "gate": best.get("gate", {}),
                    "response_mode": "compact",
                    "summary": best.get("summary"),
                    "generated_at": utc_now_iso(),
                }
            self._update_session_metrics(session)
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def run_round5_replay_batch(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("session_id") and bool(payload.get("detach")) and not payload.get("_internal_detached_worker"):
            session = self.store.load(str(payload["session_id"]))
            active_operation = self._refresh_active_operation(session)
            operation_fingerprint = self._operation_fingerprint("run_round5_replay_batch", payload)
            if active_operation is not None and active_operation.get("status") == "running":
                if active_operation.get("fingerprint") == operation_fingerprint:
                    return self._detached_operation_response(session, active_operation, reused=True)
                raise ValueError(
                    f"Session {session.session_id} already has running operation {active_operation.get('operation_id')}"
                )
            return self._start_detached_operation(
                session,
                tool_name="run_round5_replay_batch",
                payload=payload,
                fingerprint=operation_fingerprint,
            )
        candidate_labels = self._resolve_candidate_label_inputs(payload.get("candidate_labels", []))
        if candidate_labels:
            if payload.get("session_id") and not payload.get("_operation_id") and not payload.get("_internal_detached_worker"):
                session = self.store.load(str(payload["session_id"]))
                active_operation = self._refresh_active_operation(session)
                operation_fingerprint = self._operation_fingerprint("run_round5_replay_batch", payload)
                if active_operation is not None and active_operation.get("status") == "running":
                    if active_operation.get("fingerprint") == operation_fingerprint:
                        return self._detached_operation_response(session, active_operation, reused=True)
                    raise ValueError(
                        f"Session {session.session_id} already has running operation {active_operation.get('operation_id')}"
                    )
                operation = self._begin_operation(
                    session,
                    tool_name="run_round5_replay_batch",
                    payload=payload,
                    fingerprint=operation_fingerprint,
                    detached=False,
                )
                try:
                    result = self._run_round5_replay_batch_for_labels(
                        {**payload, "_operation_id": operation.get("operation_id")},
                        candidate_labels,
                    )
                except OperationCancelled as exc:
                    cancelled_session = self.store.load(session.session_id)
                    self._complete_operation(cancelled_session, operation, status="cancelled", summary=str(exc), error=str(exc))
                    return {
                        "session_id": session.session_id,
                        "status": "cancelled",
                        "summary": str(exc),
                        "next_action": "get_session_status",
                    }
                except Exception as exc:
                    failed_session = self.store.load(session.session_id)
                    self._complete_operation(failed_session, operation, status="failed", summary=str(exc), error=str(exc))
                    raise
                completed_session = self.store.load(session.session_id)
                current_operation = completed_session.evidence_snapshots.get("active_operation")
                if not (
                    isinstance(current_operation, dict)
                    and current_operation.get("operation_id") == operation.get("operation_id")
                ):
                    current_operation = operation
                self._complete_operation(
                    completed_session,
                    current_operation,
                    status="completed",
                    summary=str(result.get("summary") or "Round 5 replay batch completed."),
                )
                return {**result, "operation": self._compact_operation(current_operation)}
            return self._run_round5_replay_batch_for_labels(payload, candidate_labels)
        candidate_path = self._explicit_replay_candidate_path(payload, replay_round="Round 5")
        if not candidate_path.exists():
            raise FileNotFoundError(f"Missing Round 5 candidate: {candidate_path}")
        candidate_label = str(payload.get("candidate_label") or self._candidate_label_for_replay_path(candidate_path))
        candidate_preflight = dict(preflight_candidate_path(candidate_path))
        if candidate_preflight.get("status") != "pass":
            raise ValueError(
                "Round 5 replay candidate failed preflight: "
                + json.dumps(candidate_preflight.get("failures", []), sort_keys=True)
            )
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        trader_data_threshold = self._trader_data_internal_safety_threshold(payload, session)
        artifact_dir = self.store.artifact_dir(session.session_id) if session is not None else ROOT / "tasks" / "generated" / "round5_mcp"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        days = [int(item) for item in payload.get("days", [2, 3, 4])]
        queue_shares = [float(item) for item in payload.get("queue_shares", [0.0, 0.25])]
        include_taker = bool(payload.get("include_taker", True))
        include_day4_q25 = bool(payload.get("include_day4_q25", True))
        timestamp_max = int(payload.get("timestamp_max") or ROUND5_FULL_HORIZON_TIMESTAMP)
        market_trade_lag = int(payload.get("market_trade_lag") or 1)
        timeout_seconds = float(payload.get("timeout_seconds") or (self._command_timeout(session) if session is not None else 300.0))

        configs: List[Dict[str, Any]] = []
        if include_taker:
            configs.append({"name": "taker", "passive": False, "queue_share": None, "days": days})
        for share in queue_shares:
            configs.append({"name": f"q{int(round(share * 100))}", "passive": True, "queue_share": share, "days": days})
        if include_day4_q25:
            configs.append({"name": "day4_q25", "passive": True, "queue_share": 0.25, "days": [4]})

        batch_id = uuid4().hex[:10]
        response_mode = str(payload.get("response_mode") or "full")
        runs: List[Dict[str, Any]] = []
        for config_index, config in enumerate(configs, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="round5_replay_run",
                summary=f"Round 5 replay {candidate_label} config {config_index}/{len(configs)}: {config['name']}.",
                step_index=3,
                progress={
                    "replay_round": "ROUND_5",
                    "candidate_label": candidate_label,
                    "config_index": config_index,
                    "config_count": len(configs),
                    "completed_config_count": len(runs),
                    "latest_config": config["name"],
                },
                operation_id=payload.get("_operation_id"),
            )
            output_path = artifact_dir / f"round5_replay_{candidate_path.stem}_{config['name']}_{batch_id}.json"
            command = [
                sys.executable,
                str(SCRIPTS / "round5_replay.py"),
                "--candidate",
                str(candidate_path),
                "--days",
                *[str(day) for day in config["days"]],
                "--timestamp-max",
                str(timestamp_max),
                "--market-trade-lag",
                str(market_trade_lag),
                "--output",
                str(output_path),
                "--quiet",
            ]
            if config["passive"]:
                command.extend(["--passive", "--queue-share", str(config["queue_share"])])
            self._run_command(command, timeout_seconds=timeout_seconds)
            payload_out = json.loads(output_path.read_text())
            runs.append(
                {
                    "name": config["name"],
                    "artifact_path": str(output_path),
                    "command": command,
                    "aggregate": payload_out.get("aggregate", {}),
                    "days": config["days"],
                    "passive": config["passive"],
                    "queue_share": config["queue_share"],
                    "timestamp_max": timestamp_max,
                    "market_trade_lag": market_trade_lag,
                }
            )
        gate = self._round5_replay_gate(runs, trader_data_internal_safety_threshold=trader_data_threshold)
        report_runs = [self._round3_compact_replay_run(run) for run in runs]
        report = {
            "candidate_label": candidate_label,
            "candidate_path": str(candidate_path),
            "candidate_preflight": candidate_preflight,
            "batch_id": batch_id,
            "trader_data_internal_safety_threshold": trader_data_threshold,
            "runs": report_runs,
            "gate": gate,
            "response_mode": response_mode,
            "summary": self._round5_replay_summary(runs, gate),
            "generated_at": utc_now_iso(),
        }
        if session is not None:
            summary_path = artifact_dir / f"round5_replay_batch_{batch_id}.json"
            summary_path.write_text(json.dumps(report, indent=2, sort_keys=True))
            session.evidence_snapshots["round5_replay_batch"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"round5_replay_batch": str(summary_path)},
                "candidate_label": candidate_label,
                "candidate_path": str(candidate_path),
                "candidate_preflight": candidate_preflight,
                "batch_id": batch_id,
                "gate": gate,
                "response_mode": response_mode,
                "summary": report["summary"],
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "round5_replay_batch",
                {"round5_replay_batch": str(summary_path)},
                artifact_type="round5_replay_batch",
                source="fresh_evaluation",
            )
            self.store.save(session)
            report["session_id"] = session.session_id
            report["artifact_path"] = str(summary_path)
        return self._replay_response(report, response_mode)

    def run_algorithm_autoresearch_experiments(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Materialize and validate direct `algorithm.py` experiment variants.

        Agent recipes may provide full source or unified diffs. The service
        writes each variant, preflights it, replays it under the requested
        round gates, and stores a ratchet-style artifact that says what was
        kept, discarded, or skipped.
        """
        session = self.store.load(str(payload["session_id"])) if payload.get("session_id") else None
        if session is not None:
            active_operation = self._refresh_active_operation(session)
            detached_worker = bool(payload.get("_internal_detached_worker"))
            operation_fingerprint = self._operation_fingerprint("run_algorithm_autoresearch_experiments", payload)
            if bool(payload.get("detach")) and not detached_worker:
                if active_operation is not None and active_operation.get("status") == "running":
                    if active_operation.get("fingerprint") == operation_fingerprint:
                        return self._detached_operation_response(session, active_operation, reused=True)
                    raise ValueError(
                        f"Session {session.session_id} already has running operation {active_operation.get('operation_id')}"
                    )
                return self._start_detached_operation(
                    session,
                    tool_name="run_algorithm_autoresearch_experiments",
                    payload=payload,
                    fingerprint=operation_fingerprint,
                )
            if (
                not detached_worker
                and active_operation is not None
                and active_operation.get("status") == "running"
                and active_operation.get("fingerprint") == operation_fingerprint
            ):
                return self._detached_operation_response(session, active_operation, reused=True)
        trader_data_threshold = self._trader_data_internal_safety_threshold(payload, session)
        artifact_dir = (
            self.store.artifact_dir(session.session_id)
            if session is not None
            else ROOT / "tasks" / "generated" / "algorithm_autoresearch"
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        variant_dir = artifact_dir / "algorithm_autoresearch_variants"
        variant_dir.mkdir(parents=True, exist_ok=True)
        base_path = Path(str(payload.get("base_candidate_path") or ROOT / "algorithm.py")).resolve()
        if not base_path.exists():
            raise FileNotFoundError(f"Missing base algorithm candidate: {base_path}")

        max_experiments = max(1, int(payload.get("max_experiments") or 6))
        fixed_time_budget = (
            max(1.0, float(payload["fixed_time_budget_seconds"]))
            if payload.get("fixed_time_budget_seconds") is not None
            else None
        )
        max_total_seconds = max(1.0, float(payload.get("max_total_runtime_seconds") or fixed_time_budget or 180.0))
        per_experiment_timeout = max(
            1.0,
            float(payload.get("per_experiment_timeout_seconds") or fixed_time_budget or 60.0),
        )
        queue_share = float(payload.get("queue_share") or 0.25)
        market_trade_lag = int(payload.get("market_trade_lag") or 1)
        requested_deep_pair_proxy_fills = bool(payload.get("deep_pair_proxy_fills", False))
        deep_pair_proxy_fills = False
        include_baseline = bool(payload.get("include_baseline", True))
        materialize_only = bool(payload.get("materialize_only", False))
        rounds = self._algorithm_experiment_rounds(session, payload)
        default_timestamp_max = ROUND5_FULL_HORIZON_TIMESTAMP if set(rounds) == {5} else ROUND4_OFFICIAL_HORIZON_TIMESTAMP
        timestamp_max = int(payload.get("timestamp_max") or default_timestamp_max)
        requested_labels = {str(label) for label in payload.get("variant_labels", []) if label}
        agent_specs = self._algorithm_experiment_agent_recipe_specs(payload)
        deadline = time.monotonic() + max_total_seconds
        batch_id = uuid4().hex[:10]

        base_source = base_path.read_text()
        selected_specs: List[Dict[str, Any]] = []
        all_variant_specs = self._algorithm_experiment_variant_specs(base_source)
        if agent_specs:
            selected_specs.extend(agent_specs[:max_experiments])
        if requested_labels and not agent_specs:
            available_labels = {
                token
                for spec in all_variant_specs
                for token in (str(spec.get("variant_key") or ""), str(spec.get("label") or ""))
                if token
            }
            unknown_labels = sorted(requested_labels - available_labels)
            if unknown_labels:
                raise ValueError(f"Unknown algorithm autoresearch variant_labels: {unknown_labels}")
        if not agent_specs:
            for spec in all_variant_specs:
                if requested_labels and str(spec["variant_key"]) not in requested_labels and str(spec["label"]) not in requested_labels:
                    continue
                if len(selected_specs) >= max_experiments:
                    break
                selected_specs.append(spec)
        dedup_identity = self._algorithm_experiment_identity(
            base_path=base_path,
            base_source=base_source,
            variant_specs=selected_specs,
            include_baseline=include_baseline,
            rounds=rounds,
            timestamp_max=timestamp_max,
            market_trade_lag=market_trade_lag,
            queue_share=queue_share,
            deep_pair_proxy_fills=deep_pair_proxy_fills,
            materialize_only=materialize_only,
            max_experiments=max_experiments,
            fixed_time_budget_seconds=fixed_time_budget,
            max_total_runtime_seconds=max_total_seconds,
            per_experiment_timeout_seconds=per_experiment_timeout,
            trader_data_internal_safety_threshold=trader_data_threshold,
            research_program=payload.get("research_program"),
        )
        experiment_fingerprint = sha256_text(stable_json(dedup_identity))
        cached = self._cached_algorithm_experiment_response(session, experiment_fingerprint)
        if cached is not None:
            return cached

        variants: List[Dict[str, Any]] = []
        if include_baseline:
            variants.append(
                {
                    "label": "baseline_current",
                    "variant_key": "baseline_current",
                    "candidate_path": str(base_path),
                    "thesis": "Current algorithm.py baseline.",
                    "modifications": [],
                    "materialized": False,
                }
            )
        for spec in selected_specs:
            try:
                variant = self._algorithm_experiment_materialize_variant(
                    base_source,
                    spec,
                    variant_dir,
                    batch_id=batch_id,
                    rounds=rounds,
                )
            except ValueError as exc:
                variant = {
                    "label": f"algo_exp_{batch_id}_{spec['variant_key']}",
                    "variant_key": spec["variant_key"],
                    "candidate_path": None,
                    "thesis": spec.get("thesis", ""),
                    "modifications": spec.get("modifications", []),
                    "materialized": False,
                    "status": "skipped",
                    "error": str(exc),
                }
            except Exception as exc:
                variant = {
                    "label": f"algo_exp_{batch_id}_{spec['variant_key']}",
                    "variant_key": spec["variant_key"],
                    "candidate_path": None,
                    "thesis": spec.get("thesis", ""),
                    "modifications": spec.get("modifications", []),
                    "materialized": False,
                    "status": "error",
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            variants.append(variant)

        results: List[Dict[str, Any]] = []
        no_materialized_agent_variants = bool(agent_specs) and not any(
            item.get("candidate_path") and item.get("variant_key") != "baseline_current"
            for item in variants
        )
        validation_skipped_reason = "no_materialized_agent_variants" if no_materialized_agent_variants else ""
        if no_materialized_agent_variants:
            materialize_only = True
        stopped_reason = validation_skipped_reason or ("materialized_only" if materialize_only else "completed")
        if materialize_only:
            for variant_index, variant in enumerate(variants, start=1):
                self._checkpoint_active_operation(
                    payload.get("session_id"),
                    phase="algorithm_variation_materialization",
                    summary=f"Materialized algorithm variant {variant_index}/{len(variants)}: {variant.get('variant_key')}.",
                    step_index=variant_index,
                    progress={
                        "variant_index": variant_index,
                        "variant_count": len(variants),
                        "latest_variant_key": variant.get("variant_key"),
                        "materialize_only": True,
                    },
                    operation_id=payload.get("_operation_id"),
                )
                errors = []
                if variant.get("error"):
                    errors.append(str(variant.get("error")))
                if not variant.get("candidate_path"):
                    status = str(variant.get("status") or "skipped")
                else:
                    preflight = variant.get("candidate_preflight", {})
                    status = "materialized_only"
                    if isinstance(preflight, dict) and preflight.get("status") not in {None, "pass"}:
                        status = "preflight_failed"
                        errors.append(json.dumps(preflight.get("failures", []), sort_keys=True))
                variant_result = {**variant, "status": status, "runs": [], "errors": errors, "rounds": rounds}
                variant_result.update(
                    self._algorithm_experiment_score_result(
                        variant_result,
                        trader_data_internal_safety_threshold=trader_data_threshold,
                    )
                )
                results.append(variant_result)
        for variant_index, variant in enumerate([] if materialize_only else variants, start=1):
            self._checkpoint_active_operation(
                payload.get("session_id"),
                phase="algorithm_experiments",
                summary=f"Algorithm experiment variant {variant_index}/{len(variants)}: {variant.get('variant_key')}.",
                step_index=variant_index,
                progress={
                    "variant_index": variant_index,
                    "variant_count": len(variants),
                    "latest_variant_key": variant.get("variant_key"),
                },
                operation_id=payload.get("_operation_id"),
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                stopped_reason = "max_total_runtime_seconds"
                variant_result = {**variant, "status": "budget_not_started", "runs": [], "errors": ["budget exhausted"]}
                variant_result.update(
                    self._algorithm_experiment_score_result(
                        variant_result,
                        trader_data_internal_safety_threshold=trader_data_threshold,
                    )
                )
                results.append(variant_result)
                continue
            candidate_path_raw = variant.get("candidate_path")
            if not candidate_path_raw:
                variant_result = {**variant, "status": variant.get("status", "skipped"), "runs": [], "errors": [str(variant.get("error") or "not materialized")]}
                variant_result.update(
                    self._algorithm_experiment_score_result(
                        variant_result,
                        trader_data_internal_safety_threshold=trader_data_threshold,
                    )
                )
                results.append(variant_result)
                continue
            candidate_path = Path(str(candidate_path_raw))
            candidate_preflight = dict(preflight_candidate_path(candidate_path))
            variant_result = {
                **variant,
                "status": "running",
                "candidate_preflight": candidate_preflight,
                "rounds": rounds,
                "runs": [],
                "errors": [],
            }
            if candidate_preflight.get("status") != "pass":
                variant_result["status"] = "preflight_failed"
                variant_result["errors"].append(json.dumps(candidate_preflight.get("failures", []), sort_keys=True))
                variant_result.update(
                    self._algorithm_experiment_score_result(
                        variant_result,
                        trader_data_internal_safety_threshold=trader_data_threshold,
                    )
                )
                results.append(variant_result)
                continue
            if candidate_path.stat().st_size > 100000:
                variant_result["status"] = "preflight_failed"
                variant_result["errors"].append("candidate exceeds 100000 byte submission limit")
                variant_result.update(
                    self._algorithm_experiment_score_result(
                        variant_result,
                        trader_data_internal_safety_threshold=trader_data_threshold,
                    )
                )
                results.append(variant_result)
                continue

            for round_number in rounds:
                for split in self._algorithm_experiment_split_plan(round_number):
                    self._checkpoint_active_operation(
                        payload.get("session_id"),
                        phase="algorithm_experiments",
                        summary=(
                            f"Algorithm experiment {variant.get('variant_key')} "
                            f"ROUND_{round_number} {split['split']}."
                        ),
                        step_index=variant_index,
                        progress={
                            "variant_index": variant_index,
                            "variant_count": len(variants),
                            "latest_variant_key": variant.get("variant_key"),
                            "round": int(round_number),
                            "split": split["split"],
                        },
                        operation_id=payload.get("_operation_id"),
                    )
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        stopped_reason = "max_total_runtime_seconds"
                        variant_result["errors"].append("budget exhausted")
                        break
                    output_path = artifact_dir / (
                        f"algorithm_autoresearch_{variant['variant_key']}_r{round_number}_{split['split']}_{batch_id}.json"
                    )
                    try:
                        run = self._algorithm_experiment_run_replay(
                            candidate_path,
                            output_path,
                            round_number=round_number,
                            days=list(split["days"]),
                            split_name=str(split["split"]),
                            timeout_seconds=min(per_experiment_timeout, max(1.0, remaining)),
                            queue_share=queue_share,
                            timestamp_max=timestamp_max,
                            market_trade_lag=market_trade_lag,
                            deep_pair_proxy_fills=deep_pair_proxy_fills,
                        )
                        variant_result["runs"].append(run)
                    except Exception as exc:
                        variant_result["errors"].append(str(exc))
                        if isinstance(exc, TimeoutError):
                            stopped_reason = "max_total_runtime_seconds"
                        break
                if variant_result["errors"]:
                    break
            variant_result["status"] = "completed" if variant_result["runs"] and not variant_result["errors"] else "failed"
            variant_result.update(
                self._algorithm_experiment_score_result(
                    variant_result,
                    trader_data_internal_safety_threshold=trader_data_threshold,
                )
            )
            results.append(variant_result)

        baseline = next((item for item in results if item.get("variant_key") == "baseline_current"), None)
        baseline_available = isinstance(baseline, dict)
        baseline_score = float(baseline.get("robust_score", 0.0) if baseline_available else 0.0)
        baseline_drawdown = (
            float(baseline.get("max_day_drawdown", 0.0) or 0.0)
            if baseline_available
            else None
        )
        for result in results:
            result["baseline_delta_available"] = baseline_available
            if baseline_available:
                result["improvement_vs_baseline"] = round(
                    float(result.get("robust_score", 0.0) or 0.0) - baseline_score,
                    3,
                )
            else:
                result["improvement_vs_baseline"] = None
                result["improvement_vs_baseline_unavailable_reason"] = "baseline_not_included"
            if baseline_drawdown is not None:
                result["max_day_drawdown_delta_vs_baseline"] = round(
                    float(result.get("max_day_drawdown", 0.0) or 0.0) - baseline_drawdown,
                    3,
                )
            else:
                result["max_day_drawdown_delta_vs_baseline"] = None
            result["tie_breaker"] = self._algorithm_result_tie_breaker(result, base_source)
        for result in results:
            result["ratchet_decision"] = self._algorithm_experiment_ratchet_decision(result, baseline)
        ranked = sorted(results, key=self._algorithm_experiment_rank_key, reverse=True)
        best = next((item for item in ranked if item.get("variant_key") != "baseline_current"), ranked[0] if ranked else {})
        ratchet = self._algorithm_experiment_ratchet(best, results)
        summary = self._algorithm_experiment_summary(best, baseline, stopped_reason)
        summary_path = artifact_dir / f"algorithm_autoresearch_experiments_{batch_id}.json"
        registered_candidates: List[Dict[str, Any]] = []
        if session is not None:
            registered_candidates = self._register_kept_algorithm_experiment_variants(
                session,
                results,
                batch_id=batch_id,
                summary_path=summary_path,
                base_source=base_source,
            )
            if registered_candidates:
                ratchet["registered_candidate_count"] = len(registered_candidates)
                ratchet["registered_candidate_labels"] = [
                    str(item.get("candidate_label") or "") for item in registered_candidates
                ]
        variant_status_counts = self._algorithm_variant_status_counts(results)
        artifact = {
            "experiment_kind": "algorithm_autoresearch_experiments",
            "batch_id": batch_id,
            "base_candidate_path": str(base_path),
            "dedup_identity": dedup_identity,
            "dedup_fingerprint": experiment_fingerprint,
            "rounds": rounds,
            "queue_share": queue_share,
            "timestamp_max": timestamp_max,
            "market_trade_lag": market_trade_lag,
            "deep_pair_proxy_fills": deep_pair_proxy_fills,
            "requested_deep_pair_proxy_fills": requested_deep_pair_proxy_fills,
            "materialize_only": materialize_only,
            "validation_skipped_reason": validation_skipped_reason,
            "autoresearch_loop_kind": "karpathy_single_file_fixed_budget_v1",
            "agent_authored_recipe_count": len(agent_specs),
            "research_program": payload.get("research_program"),
            "trader_data_internal_safety_threshold": trader_data_threshold,
            "proxy_scenario_note": (
                "Requested deep-pair proxy fills are not used for promotion scoring; run Round 4 replay with proxy enabled only as scenario evidence."
                if requested_deep_pair_proxy_fills
                else ""
            ),
            "max_experiments": max_experiments,
            "fixed_time_budget_seconds": fixed_time_budget,
            "max_total_runtime_seconds": max_total_seconds,
            "per_experiment_timeout_seconds": per_experiment_timeout,
            "baseline_variant": baseline,
            "best_variant": best,
            "ratchet": ratchet,
            "registered_candidates": registered_candidates,
            "variants": results,
            **variant_status_counts,
            "variant_paths": [str(item.get("candidate_path")) for item in results if item.get("candidate_path")],
            "ranked_labels": [str(item.get("label") or "") for item in ranked],
            "stopped_reason": stopped_reason,
            "summary": summary,
            "generated_at": utc_now_iso(),
        }
        summary_path.write_text(json.dumps(artifact, indent=2, sort_keys=True))
        if session is not None:
            session.evidence_snapshots["algorithm_autoresearch_experiments"] = {
                "artifact_path": str(summary_path),
                "artifact_paths": {"algorithm_autoresearch_experiments": str(summary_path)},
                "batch_id": batch_id,
                "best_variant": best,
                "baseline_variant": baseline,
                "ratchet": ratchet,
                **variant_status_counts,
                "stopped_reason": stopped_reason,
                "summary": summary,
                "registered_candidate_count": len(registered_candidates),
                "registered_candidate_labels": [
                    str(item.get("candidate_label") or "") for item in registered_candidates
                ],
                "registered_candidates": registered_candidates,
                "generated_at": utc_now_iso(),
            }
            self._stamp_snapshot_artifacts(
                session,
                "algorithm_autoresearch_experiments",
                {"algorithm_autoresearch_experiments": str(summary_path)},
                artifact_type="algorithm_autoresearch_experiments",
                source="fresh_evaluation",
            )
            session.experiments.append(
                self._new_experiment_record(
                    session,
                    experiment_kind="algorithm_autoresearch_experiments",
                    fingerprint=experiment_fingerprint,
                    command=["run_algorithm_autoresearch_experiments"],
                    script_path=";".join(str(self._algorithm_experiment_replay_script(round_number)) for round_number in rounds),
                    artifact_paths={"algorithm_autoresearch_experiments": str(summary_path)},
                    summary=summary,
                    cache_metadata={
                        "status": "fresh",
                        "stopped_reason": stopped_reason,
                        "dedup_identity": dedup_identity,
                    },
                )
            )
            session.last_summary = summary
            session.status = "paused"
            if (
                best
                and best.get("variant_key") != "baseline_current"
                and best.get("ratchet_decision") == "keep"
            ):
                session.next_action = "request_patch_plan"
            self._update_session_metrics(session)
            self._sync_history(session)
            self.store.save(session)
        return {
            "session_id": session.session_id if session is not None else None,
            "artifact_path": str(summary_path),
            "summary": summary,
            "stopped_reason": stopped_reason,
            **variant_status_counts,
            "baseline_variant": baseline,
            "best_variant": best,
            "ratchet": ratchet,
            "registered_candidates": registered_candidates,
            "registered_candidate_count": len(registered_candidates),
            "variant_paths": [str(item.get("candidate_path")) for item in results if item.get("candidate_path")],
            "ranked_labels": [str(item.get("label") or "") for item in ranked],
        }

    def _algorithm_experiment_identity(
        self,
        *,
        base_path: Path,
        base_source: str,
        variant_specs: List[Dict[str, Any]],
        include_baseline: bool,
        rounds: List[int],
        timestamp_max: int,
        market_trade_lag: int,
        queue_share: float,
        deep_pair_proxy_fills: bool,
        materialize_only: bool,
        max_experiments: int,
        fixed_time_budget_seconds: Optional[float],
        max_total_runtime_seconds: float,
        per_experiment_timeout_seconds: float,
        trader_data_internal_safety_threshold: int,
        research_program: Optional[str],
    ) -> Dict[str, Any]:
        return {
            "identity_kind": "algorithm_autoresearch_experiments_v5",
            "base_candidate_path": str(base_path),
            "base_code_hash": sha256_text(base_source),
            "include_baseline": include_baseline,
            "max_experiments": int(max_experiments),
            "fixed_time_budget_seconds": fixed_time_budget_seconds,
            "max_total_runtime_seconds": float(max_total_runtime_seconds),
            "per_experiment_timeout_seconds": float(per_experiment_timeout_seconds),
            "research_program_hash": sha256_text(str(research_program or "")) if research_program else "",
            "variant_specs": [
                {
                    "variant_key": str(spec.get("variant_key") or ""),
                    "source_kind": str(spec.get("source_kind") or "deterministic_replacements"),
                    "replacements": list(spec.get("replacements") or []),
                    "modifications": list(spec.get("modifications") or []),
                    "thesis": str(spec.get("thesis") or ""),
                    "source_hash": sha256_text(str(spec.get("source") or "")) if spec.get("source") else "",
                    "unified_diff_hash": sha256_text(str(spec.get("unified_diff") or "")) if spec.get("unified_diff") else "",
                    "agent_metadata": spec.get("agent_metadata") or {},
                }
                for spec in variant_specs
            ],
            "rounds": [int(round_number) for round_number in rounds],
            "timestamp_max": int(timestamp_max),
            "market_trade_lag": int(market_trade_lag),
            "queue_share": float(queue_share),
            "deep_pair_proxy_fills": bool(deep_pair_proxy_fills),
            "materialize_only": bool(materialize_only),
            "trader_data_internal_safety_threshold": int(trader_data_internal_safety_threshold),
            "replay_script_hashes": {
                f"ROUND_{int(round_number)}": sha256_file(self._algorithm_experiment_replay_script(round_number))
                for round_number in rounds
            },
        }

    def _algorithm_variant_status_counts(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        status_counts: Dict[str, int] = {}
        for item in results:
            status = str(item.get("status") or "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
        skipped_statuses = {"skipped", "preflight_failed", "budget_not_started"}
        error_statuses = {"error", "failed"}
        return {
            "variant_count": len(results),
            "materialized_variant_count": len([item for item in results if item.get("candidate_path")]),
            "completed_variant_count": len([item for item in results if item.get("status") == "completed"]),
            "skipped_variant_count": len([item for item in results if str(item.get("status") or "") in skipped_statuses]),
            "error_variant_count": len([item for item in results if str(item.get("status") or "") in error_statuses]),
            "variant_status_counts": status_counts,
            "materialization_failures": [
                {
                    "label": item.get("label"),
                    "variant_key": item.get("variant_key"),
                    "status": item.get("status"),
                    "error": item.get("error") or "; ".join(str(error) for error in item.get("errors", []) if error),
                }
                for item in results
                if str(item.get("status") or "") in skipped_statuses | error_statuses
            ],
        }

    def _cached_algorithm_experiment_response(
        self,
        session: Optional[SessionState],
        fingerprint: str,
    ) -> Optional[Dict[str, Any]]:
        if session is None:
            return None
        for experiment in reversed(session.experiments):
            if experiment.experiment_kind != "algorithm_autoresearch_experiments":
                continue
            if experiment.fingerprint != fingerprint:
                continue
            artifact_path_raw = experiment.artifact_paths.get("algorithm_autoresearch_experiments")
            if not artifact_path_raw:
                continue
            artifact_path = Path(str(artifact_path_raw))
            if not artifact_path.exists():
                continue
            artifact = json.loads(artifact_path.read_text())
            if str(artifact.get("stopped_reason") or "") != "completed":
                continue
            variants = [item for item in artifact.get("variants", []) if isinstance(item, dict)]
            if any(str(item.get("status") or "") in {"budget_not_started", "failed"} for item in variants):
                continue
            base_path_raw = artifact.get("base_candidate_path") or ROOT / "algorithm.py"
            base_path = Path(str(base_path_raw))
            base_source = base_path.read_text() if base_path.exists() else (ROOT / "algorithm.py").read_text()
            for item in variants:
                item.setdefault("tie_breaker", self._algorithm_result_tie_breaker(item, base_source))
            best = artifact.get("best_variant", {}) if isinstance(artifact, dict) else {}
            if isinstance(best, dict):
                best.setdefault("tie_breaker", self._algorithm_result_tie_breaker(best, base_source))
            baseline = artifact.get("baseline_variant", {}) if isinstance(artifact, dict) else {}
            ranked_labels = list(artifact.get("ranked_labels", [])) if isinstance(artifact, dict) else []
            summary = str(artifact.get("summary") or experiment.summary)
            registered_candidates = self._register_kept_algorithm_experiment_variants(
                session,
                variants,
                batch_id=str(artifact.get("batch_id") or fingerprint[:10]),
                summary_path=artifact_path,
                base_source=base_source,
            )
            session.evidence_snapshots["algorithm_autoresearch_experiments"] = {
                "artifact_path": str(artifact_path),
                "artifact_paths": {"algorithm_autoresearch_experiments": str(artifact_path)},
                "batch_id": artifact.get("batch_id"),
                "best_variant": best,
                "baseline_variant": baseline,
                **self._algorithm_variant_status_counts(variants),
                "stopped_reason": artifact.get("stopped_reason"),
                "summary": summary,
                "dedup_status": "hit",
                "dedup_fingerprint": fingerprint,
                "registered_candidate_count": len(registered_candidates),
                "registered_candidate_labels": [
                    str(item.get("candidate_label") or "") for item in registered_candidates
                ],
                "registered_candidates": registered_candidates,
                "generated_at": utc_now_iso(),
            }
            session.last_summary = f"Reused cached algorithm autoresearch experiment {artifact.get('batch_id')}: {summary}"
            session.status = "paused"
            if (
                best
                and best.get("variant_key") != "baseline_current"
                and best.get("ratchet_decision") == "keep"
            ):
                session.next_action = "request_patch_plan"
            self.store.save(session)
            return {
                "session_id": session.session_id,
                "artifact_path": str(artifact_path),
                "summary": session.last_summary,
                "stopped_reason": artifact.get("stopped_reason"),
                **self._algorithm_variant_status_counts(variants),
                "baseline_variant": baseline,
                "best_variant": best,
                "ranked_labels": ranked_labels,
                "registered_candidates": registered_candidates,
                "registered_candidate_count": len(registered_candidates),
                "dedup_status": "hit",
                "dedup_fingerprint": fingerprint,
            }
        return None

    def _algorithm_experiment_agent_recipe_specs(self, payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        for index, raw_recipe in enumerate(payload.get("agent_recipes") or [], start=1):
            if not isinstance(raw_recipe, dict):
                raise ValueError("agent_recipes items must be objects")
            raw_label = str(raw_recipe.get("label") or f"agent_recipe_{index}").strip()
            variant_key = self._safe_algorithm_variant_key(raw_label or f"agent_recipe_{index}")
            source = str(raw_recipe.get("source") or "")
            unified_diff = str(raw_recipe.get("unified_diff") or "")
            if not source and not unified_diff:
                raise ValueError(
                    "Each agent_recipe must supply source, unified_diff, or both; "
                    "source is preferred when both are present"
                )
            metadata = raw_recipe.get("metadata") if isinstance(raw_recipe.get("metadata"), dict) else {}
            raw_modifications = metadata.get("modifications")
            if isinstance(raw_modifications, list):
                modifications = [str(item) for item in raw_modifications if item]
            elif raw_modifications:
                modifications = [str(raw_modifications)]
            else:
                modifications = [raw_label]
            spec = {
                "variant_key": variant_key,
                "label": raw_label,
                "thesis": str(raw_recipe.get("hypothesis") or raw_recipe.get("thesis") or ""),
                "modifications": modifications,
                "source": source,
                "unified_diff": unified_diff,
                "agent_metadata": metadata,
                "source_kind": "agent_source" if source else "agent_unified_diff",
            }
            specs.append(spec)
        seen: set[str] = set()
        for spec in specs:
            key = str(spec["variant_key"])
            if key in seen:
                raise ValueError(f"Duplicate agent recipe label/variant_key: {key}")
            seen.add(key)
        return specs

    def _safe_algorithm_variant_key(self, label: str) -> str:
        cleaned = "".join(char.lower() if char.isalnum() else "_" for char in label.strip())
        cleaned = "_".join(part for part in cleaned.split("_") if part)
        return cleaned[:80] or "agent_recipe"

    def _algorithm_experiment_rounds(self, session: Optional[SessionState], payload: Dict[str, Any]) -> List[int]:
        raw_rounds = payload.get("rounds")
        if raw_rounds:
            rounds = []
            for item in raw_rounds:
                token = str(item).strip().upper().replace("ROUND_", "")
                if token in {"3", "4", "5"}:
                    rounds.append(int(token))
                else:
                    raise ValueError(f"Unsupported algorithm experiment round: {item}")
            return self._dedupe(rounds)
        if session is not None and self._dataset_scope_round(session) == "ROUND_5":
            return [5]
        if session is not None and self._dataset_scope_round(session) in {"ROUND_3", "ROUND_4"}:
            return [3, 4]
        return [3, 4]

    def _algorithm_experiment_split_plan(self, round_number: int) -> List[Dict[str, Any]]:
        if int(round_number) == 5:
            return [{"split": "discovery", "days": [2, 3]}, {"split": "holdout", "days": [4]}]
        if int(round_number) == 4:
            return [{"split": "discovery", "days": [1, 2]}, {"split": "holdout", "days": [3]}]
        if int(round_number) == 3:
            return [{"split": "discovery", "days": [0, 1]}, {"split": "holdout", "days": [2]}]
        raise ValueError(f"Unsupported algorithm experiment round: {round_number}")

    def _algorithm_experiment_variant_specs(self, source: str) -> List[Dict[str, Any]]:
        if "'VEV_4000': 18" not in source and "DP_MAX_ORDER_SIZE = 4" in source:
            return [
                {
                    "variant_key": "deep_caps_tight",
                    "label": "deep caps tight",
                    "thesis": "Reduce strongest-signal execution size to seek lower drawdown.",
                    "replacements": [("DP_MAX_ORDER_SIZE = 4", "DP_MAX_ORDER_SIZE = 3")],
                    "modifications": ["DP max order size 4->3"],
                },
                {
                    "variant_key": "deep_caps_wide",
                    "label": "deep caps wide",
                    "thesis": "Allow larger strongest-signal execution when spread/edge gates support it.",
                    "replacements": [("DP_MAX_ORDER_SIZE = 4", "DP_MAX_ORDER_SIZE = 5")],
                    "modifications": ["DP max order size 4->5"],
                },
                {
                    "variant_key": "deep_delta_tight",
                    "label": "deep delta tight",
                    "thesis": "Require stronger residual edge before higher-conviction execution.",
                    "replacements": [("STRONG_SIGNAL_EDGE_MULT = 1.70", "STRONG_SIGNAL_EDGE_MULT = 1.95")],
                    "modifications": ["strong signal edge mult 1.70->1.95"],
                },
                {
                    "variant_key": "deep_reservation_soft",
                    "label": "deep reservation soft",
                    "thesis": "Lean less on family factor residuals and more on direct fair-value models.",
                    "replacements": [("DEFAULT_FACTOR_BLEND = 0.10", "DEFAULT_FACTOR_BLEND = 0.08")],
                    "modifications": ["default factor blend 0.10->0.08"],
                },
                {
                    "variant_key": "deep_reservation_strong",
                    "label": "deep reservation strong",
                    "thesis": "Lean more on family factor residuals when historical replay supports it.",
                    "replacements": [("DEFAULT_FACTOR_BLEND = 0.10", "DEFAULT_FACTOR_BLEND = 0.14")],
                    "modifications": ["default factor blend 0.10->0.14"],
                },
                {
                    "variant_key": "taker_probe_off",
                    "label": "taker probe off",
                    "thesis": "Ablate legacy taker-probe compatibility knob and preserve deterministic test coverage.",
                    "replacements": [("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0")],
                    "modifications": ["deep taker probe total 4->0"],
                },
                {
                    "variant_key": "taker_probe_selective",
                    "label": "taker probe selective",
                    "thesis": "Demand stronger residual edge before aggressive execution.",
                    "replacements": [("STRONG_SIGNAL_EDGE_MULT = 1.70", "STRONG_SIGNAL_EDGE_MULT = 2.10")],
                    "modifications": ["strong signal edge mult 1.70->2.10"],
                },
                {
                    "variant_key": "taker_probe_broad",
                    "label": "taker probe broad",
                    "thesis": "Permit more aggressive execution on moderate residual edges.",
                    "replacements": [("STRONG_SIGNAL_EDGE_MULT = 1.70", "STRONG_SIGNAL_EDGE_MULT = 1.45")],
                    "modifications": ["strong signal edge mult 1.70->1.45"],
                },
                {
                    "variant_key": "iv_caps_off",
                    "label": "iv caps off",
                    "thesis": "Ablate the most horizon-sensitive oxygen residual sleeve.",
                    "replacements": [('    "OXYGEN_SHAKE_EVENING_BREATH": 10,', '    "OXYGEN_SHAKE_EVENING_BREATH": 0,')],
                    "modifications": ["OXYGEN_SHAKE_EVENING_BREATH cap 10->0"],
                },
                {
                    "variant_key": "iv_caps_double",
                    "label": "iv caps double",
                    "thesis": "Increase base order size to test whether fill opportunity is underused.",
                    "replacements": [("ORDER_SIZE = 2", "ORDER_SIZE = 3")],
                    "modifications": ["order size 2->3"],
                },
                {
                    "variant_key": "iv_entry_tight",
                    "label": "iv entry tight",
                    "thesis": "Demand more absolute edge before residual entries.",
                    "replacements": [("MIN_EDGE = 6.0", "MIN_EDGE = 8.0")],
                    "modifications": ["min edge 6->8"],
                },
                {
                    "variant_key": "risk_gates_tight",
                    "label": "risk gates tight",
                    "thesis": "Tighten family residual z-score gates on broad and special products.",
                    "replacements": [
                        ("GENERAL_FACTOR_Z_LIMIT = 2.75", "GENERAL_FACTOR_Z_LIMIT = 2.25"),
                        ("SPECIAL_FACTOR_Z_LIMIT = 1.90", "SPECIAL_FACTOR_Z_LIMIT = 1.50"),
                    ],
                    "modifications": ["general factor z 2.75->2.25", "special factor z 1.90->1.50"],
                },
            ]
        return [
            {
                "variant_key": "deep_caps_tight",
                "label": "deep caps tight",
                "thesis": "Reduce deep-option inventory to seek lower drawdown and higher risk-adjusted return.",
                "replacements": [("'VEV_4000': 18", "'VEV_4000': 14"), ("'VEV_4500': 16", "'VEV_4500': 12")],
                "modifications": ["VEV_4000 cap 18->14", "VEV_4500 cap 16->12"],
            },
            {
                "variant_key": "deep_caps_wide",
                "label": "deep caps wide",
                "thesis": "Allow more confirmed deep-option inventory when replay Sharpe supports it.",
                "replacements": [("'VEV_4000': 18", "'VEV_4000': 22"), ("'VEV_4500': 16", "'VEV_4500': 18")],
                "modifications": ["VEV_4000 cap 18->22", "VEV_4500 cap 16->18"],
            },
            {
                "variant_key": "deep_delta_tight",
                "label": "deep delta tight",
                "thesis": "Cut correlated deep-call delta exposure to improve Sortino under cliffs.",
                "replacements": [("DEEP_NET_DELTA_LIMIT = 5", "DEEP_NET_DELTA_LIMIT = 3"), ("DEEP_RISK_NET_DELTA_LIMIT = 3", "DEEP_RISK_NET_DELTA_LIMIT = 2")],
                "modifications": ["deep net delta 5->3", "deep risk delta 3->2"],
            },
            {
                "variant_key": "deep_reservation_soft",
                "label": "deep reservation soft",
                "thesis": "Lower counterparty reservation shift to reduce missed fills.",
                "replacements": [("DEEP_COUNTERPARTY_RESERVATION_SHIFT = 0.65", "DEEP_COUNTERPARTY_RESERVATION_SHIFT = 0.45")],
                "modifications": ["deep counterparty reservation shift 0.65->0.45"],
            },
            {
                "variant_key": "deep_reservation_strong",
                "label": "deep reservation strong",
                "thesis": "Raise counterparty reservation shift to avoid weak fills and improve drawdown.",
                "replacements": [("DEEP_COUNTERPARTY_RESERVATION_SHIFT = 0.65", "DEEP_COUNTERPARTY_RESERVATION_SHIFT = 0.85")],
                "modifications": ["deep counterparty reservation shift 0.65->0.85"],
            },
            {
                "variant_key": "taker_probe_off",
                "label": "taker probe off",
                "thesis": "Ablate taker probe to test whether passive/replay alpha survives without taker cost.",
                "replacements": [("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0")],
                "modifications": ["deep taker probe total 4->0"],
            },
            {
                "variant_key": "taker_probe_selective",
                "label": "taker probe selective",
                "thesis": "Require stronger edge before taker probe to improve Sharpe/Sortino.",
                "replacements": [("DEEP_TAKER_PROBE_EDGE_FLOOR = 8.0", "DEEP_TAKER_PROBE_EDGE_FLOOR = 10.0"), ("DEEP_TAKER_PROBE_SPREAD_MULT = 1.25", "DEEP_TAKER_PROBE_SPREAD_MULT = 1.5")],
                "modifications": ["taker edge 8->10", "taker spread mult 1.25->1.5"],
            },
            {
                "variant_key": "taker_probe_broad",
                "label": "taker probe broad",
                "thesis": "Lower taker edge to test if probe fills add robust PnL.",
                "replacements": [("DEEP_TAKER_PROBE_EDGE_FLOOR = 8.0", "DEEP_TAKER_PROBE_EDGE_FLOOR = 6.0"), ("DEEP_TAKER_PROBE_SPREAD_MULT = 1.25", "DEEP_TAKER_PROBE_SPREAD_MULT = 1.0")],
                "modifications": ["taker edge 8->6", "taker spread mult 1.25->1.0"],
            },
            {
                "variant_key": "iv_caps_off",
                "label": "iv caps off",
                "thesis": "Ablate tiny IV scalp legs to see if they hurt risk-adjusted return.",
                "replacements": [("'VEV_5200': 1", "'VEV_5200': 0"), ("'VEV_5300': 1", "'VEV_5300': 0")],
                "modifications": ["VEV_5200 cap 1->0", "VEV_5300 cap 1->0"],
            },
            {
                "variant_key": "iv_caps_double",
                "label": "iv caps double",
                "thesis": "Double proven tiny IV scalp legs only under replay safety.",
                "replacements": [("'VEV_5200': 1", "'VEV_5200': 2"), ("'VEV_5300': 1", "'VEV_5300': 2")],
                "modifications": ["VEV_5200 cap 1->2", "VEV_5300 cap 1->2"],
            },
            {
                "variant_key": "iv_entry_tight",
                "label": "iv entry tight",
                "thesis": "Demand more edge on IV scalp entries to improve drawdown.",
                "replacements": [("'VEV_5200': 0.25, 'VEV_5300': 1.5", "'VEV_5200': 0.75, 'VEV_5300': 2.0")],
                "modifications": ["IV entry edges tightened"],
            },
            {
                "variant_key": "risk_gates_tight",
                "label": "risk gates tight",
                "thesis": "Tighten HMM risk gates to cut cliff paths.",
                "replacements": [("HMM_WARN_THRESHOLD = 0.42", "HMM_WARN_THRESHOLD = 0.35"), ("HMM_BLOCK_THRESHOLD = 0.62", "HMM_BLOCK_THRESHOLD = 0.55")],
                "modifications": ["HMM warn 0.42->0.35", "HMM block 0.62->0.55"],
            },
        ]

    def _algorithm_experiment_materialize_variant(
        self,
        base_source: str,
        spec: Dict[str, Any],
        variant_dir: Path,
        *,
        batch_id: str,
        rounds: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        variant_dir.mkdir(parents=True, exist_ok=True)
        if spec.get("source"):
            mutated = str(spec.get("source") or "")
        elif spec.get("unified_diff"):
            patch_text = str(spec.get("unified_diff") or "")
            try:
                mutated = self._apply_unified_diff_to_text(base_source, patch_text)
            except ValueError as exc:
                if "does not match base source" not in str(exc):
                    raise
                mutated = self._apply_unified_diff_to_text_by_search(base_source, patch_text)
                agent_metadata = dict(spec.get("agent_metadata") or {})
                agent_metadata["unified_diff_strict_error"] = str(exc)
                agent_metadata["source_fallback"] = "search_apply_full_source"
                spec = {
                    **spec,
                    "agent_metadata": agent_metadata,
                    "source_kind": "agent_unified_diff_full_source_fallback",
                }
        else:
            mutated = base_source
            for old, new in spec.get("replacements", []):
                occurrences = mutated.count(str(old))
                if occurrences != 1:
                    raise ValueError(f"{spec['variant_key']} replacement guard failed for {old!r}: count={occurrences}")
                mutated = mutated.replace(str(old), str(new), 1)
        label = f"algo_exp_{batch_id}_{spec['variant_key']}"
        family = "round34"
        if rounds == [3]:
            family = "round3"
        elif rounds == [4]:
            family = "round4"
        elif rounds == [5]:
            family = "round5"
        metadata = {
            "recipe": "agent_algorithm_autoresearch" if spec.get("source_kind") else "round34_anchor_knob_grid",
            "family": family,
            "variant_key": spec["variant_key"],
            "source_kind": spec.get("source_kind") or "deterministic_replacements",
            "thesis": spec.get("thesis", ""),
            "modifications": spec.get("modifications", []),
            "agent_metadata": spec.get("agent_metadata") or {},
        }
        header = (
            f"# Candidate Label: {label}\n"
            f"# Candidate Metadata: {json.dumps(metadata, sort_keys=True)}\n"
            "# Generated by prosperityResearch Karpathy-style algorithm autoresearch.\n"
        )
        path = variant_dir / f"{label}.py"
        serialized = header + mutated
        path.write_text(serialized)
        compile(serialized, str(path), "exec")
        candidate_preflight = dict(preflight_candidate_path(path))
        return {
            "label": label,
            "variant_key": spec["variant_key"],
            "candidate_path": str(path),
            "thesis": spec.get("thesis", ""),
            "modifications": spec.get("modifications", []),
            "source_kind": spec.get("source_kind") or "deterministic_replacements",
            "agent_metadata": spec.get("agent_metadata") or {},
            "materialized": True,
            "candidate_preflight": candidate_preflight,
            "candidate_code_hash": sha256_file(path),
        }

    def _strip_candidate_headers_from_source(self, source: str) -> str:
        lines = source.splitlines(keepends=True)
        body_start = 0
        while body_start < len(lines):
            line = lines[body_start]
            if line.startswith("# Candidate Label:") or line.startswith("# Candidate Metadata:"):
                body_start += 1
                continue
            if line.startswith("# Generated by prosperityResearch"):
                body_start += 1
                continue
            break
        return "".join(lines[body_start:])

    def _algorithm_internal_limits(self, source: str) -> Dict[str, int]:
        match = re.search(r"INTERNAL_LIMITS\s*=\s*\{(?P<body>.*?)\}", source, re.DOTALL)
        if not match:
            return {}
        limits: Dict[str, int] = {}
        for product, raw_value in re.findall(r"'([^']+)'\s*:\s*(-?\d+)", match.group("body")):
            try:
                limits[str(product)] = int(raw_value)
            except ValueError:
                continue
        return limits

    def _algorithm_diff_lines(self, base_source: str, candidate_source: str) -> List[str]:
        return [
            line
            for line in difflib.unified_diff(
                base_source.splitlines(),
                candidate_source.splitlines(),
                lineterm="",
            )
            if line
            and line[0] in {"+", "-"}
            and not line.startswith("+++")
            and not line.startswith("---")
        ]

    def _algorithm_touched_products(self, text: str) -> List[str]:
        products = set(re.findall(r"VEV_\d+", text))
        if "HYDROGEL" in text:
            products.add("HYDROGEL_PACK")
        if "VELVET" in text:
            products.add("VELVETFRUIT_EXTRACT")
        if "DEEP_" in text or "deep" in text.lower():
            products.update({"VEV_4000", "VEV_4500"})
        return sorted(products)

    def _algorithm_changed_function_guesses(self, touched_products: List[str], diff_text: str) -> List[str]:
        guesses: set[str] = set()
        product_method = {
            "VEV_5000": "vev_5000_orders",
            "VEV_5100": "vev_5100_orders",
            "HYDROGEL_PACK": "hydrogel_orders",
            "VELVETFRUIT_EXTRACT": "velvet_orders",
        }
        for product in touched_products:
            if product in product_method:
                guesses.add(product_method[product])
            elif product in {"VEV_4000", "VEV_4500"}:
                guesses.add("deep_option_orders")
            elif product.startswith("VEV_"):
                guesses.add("iv_scalp_orders")
        for name in ("vev_5000_orders", "vev_5100_orders", "iv_scalp_orders", "hydrogel_orders", "velvet_orders"):
            if name in diff_text:
                guesses.add(name)
        return sorted(guesses)

    def _algorithm_variant_behavior_metadata(
        self,
        *,
        label: str,
        metadata: Dict[str, Any],
        base_source: str,
        candidate_source: str,
    ) -> Dict[str, Any]:
        base_limits = self._algorithm_internal_limits(base_source)
        candidate_limits = self._algorithm_internal_limits(candidate_source)
        changed_caps = {
            product: {"before": base_limits.get(product), "after": candidate_limits.get(product)}
            for product in sorted(set(base_limits) | set(candidate_limits))
            if base_limits.get(product) != candidate_limits.get(product)
        }
        active_caps = {
            product: value
            for product, value in sorted(candidate_limits.items())
            if int(value or 0) != 0
        }
        diff_lines = self._algorithm_diff_lines(base_source, candidate_source)
        diff_text = "\n".join(diff_lines + [str(item) for item in metadata.get("modifications", [])])
        touched_products = self._algorithm_touched_products(diff_text)
        behavior = {
            "behavior_kind": "algorithm_autoresearch_single_file",
            "family": metadata.get("family"),
            "recipe": metadata.get("recipe"),
            "source_kind": metadata.get("source_kind"),
            "active_internal_limits": active_caps,
            "changed_internal_limits": changed_caps,
            "touched_products": touched_products,
            "changed_function_guesses": self._algorithm_changed_function_guesses(touched_products, diff_text),
        }
        semantic_fingerprint = sha256_text(stable_json(behavior))
        repaired = dict(metadata)
        components = repaired.get("components") if isinstance(repaired.get("components"), dict) else {}
        components = dict(components)
        components["algorithm_behavior"] = behavior
        repaired["components"] = components
        repaired["semantic_fingerprint"] = semantic_fingerprint
        repaired["semantic_fingerprint_version"] = "algorithm_behavior_v1"
        repaired["clone_cluster_id"] = (
            "cluster_"
            + sha256_text(
                stable_json(
                    {
                        "family": repaired.get("family"),
                        "recipe": repaired.get("recipe"),
                        "semantic_fingerprint": semantic_fingerprint,
                    }
                )
            )[:16]
        )
        repaired["clone_cluster_version"] = "algorithm_behavior_v1"
        repaired["lineage_key"] = repaired.get("lineage_key") or sha256_text(
            stable_json({"label": label, "variant_key": repaired.get("variant_key")})
        )[:16]
        return generated_candidate_semantic_metadata(label, repaired, candidate_source)

    def _algorithm_result_fill_likelihood(self, result: Dict[str, Any]) -> float:
        score = 0.0

        def add_from(value: Any, key: str = "") -> None:
            nonlocal score
            if isinstance(value, dict):
                if key == "passive_fill_ratio":
                    for ratio in value.values():
                        try:
                            score += float(ratio or 0.0)
                        except (TypeError, ValueError):
                            continue
                for child_key, child_value in value.items():
                    add_from(child_value, str(child_key))
                return
            if key in {"official_fill_rate", "marketable_qty_ratio", "next_public_overlap_ratio", "same_public_overlap_ratio"}:
                try:
                    score += float(value or 0.0)
                except (TypeError, ValueError):
                    pass
            elif key == "marketable_qty":
                try:
                    score += min(1.0, float(value or 0.0) / 10.0)
                except (TypeError, ValueError):
                    pass

        for run in result.get("runs", []):
            if isinstance(run, dict):
                add_from(run.get("aggregate", {}))
        return round(score, 6)

    def _algorithm_result_submitted_order_count(self, result: Dict[str, Any]) -> Optional[int]:
        totals: List[int] = []

        def leaf_order_total(value: Any) -> int:
            if not isinstance(value, dict):
                return 0
            if "orders" in value:
                try:
                    return int(value.get("orders") or 0)
                except (TypeError, ValueError):
                    return 0
            return sum(leaf_order_total(child) for child in value.values())

        for run in result.get("runs", []):
            if not isinstance(run, dict):
                continue
            aggregate = run.get("aggregate", {}) if isinstance(run.get("aggregate"), dict) else {}
            for key in ("submitted_order_count", "order_count", "orders"):
                if key in aggregate:
                    try:
                        totals.append(int(aggregate.get(key) or 0))
                        break
                    except (TypeError, ValueError):
                        pass
            intent = aggregate.get("order_intent_summary")
            if isinstance(intent, dict):
                for section_key in ("by_product", "by_likelihood", "by_product_relation"):
                    section = intent.get(section_key)
                    if isinstance(section, dict):
                        totals.append(leaf_order_total(section))
                        break
                else:
                    totals.append(leaf_order_total(intent))
        if not totals:
            tie = result.get("tie_breaker", {}) if isinstance(result.get("tie_breaker"), dict) else {}
            for key in ("submitted_order_count", "order_count", "orders"):
                if key in tie:
                    try:
                        return int(tie.get(key) or 0)
                    except (TypeError, ValueError):
                        continue
            return None
        return sum(totals)

    def _algorithm_result_tie_breaker(self, result: Dict[str, Any], base_source: str) -> Dict[str, Any]:
        candidate_path_raw = result.get("candidate_path")
        candidate_source = ""
        if candidate_path_raw:
            path = Path(str(candidate_path_raw))
            if path.exists() and path.is_file():
                candidate_source = self._strip_candidate_headers_from_source(path.read_text())
        base_limits = self._algorithm_internal_limits(base_source)
        candidate_limits = self._algorithm_internal_limits(candidate_source)
        touched_caps = [
            product
            for product in sorted(set(base_limits) | set(candidate_limits))
            if base_limits.get(product) != candidate_limits.get(product)
        ]
        max_product_drawdown = 0.0
        for run in result.get("runs", []):
            if not isinstance(run, dict):
                continue
            product_drawdown = run.get("product_max_drawdown", {})
            if isinstance(product_drawdown, dict):
                for value in product_drawdown.values():
                    try:
                        max_product_drawdown = max(max_product_drawdown, float(value or 0.0))
                    except (TypeError, ValueError):
                        continue
        return {
            "tie_breaker_kind": "algorithm_autoresearch_safety_v1",
            "touched_cap_count": len(touched_caps),
            "touched_caps": touched_caps,
            "max_product_drawdown": round(max_product_drawdown, 3),
            "submitted_order_count": self._algorithm_result_submitted_order_count(result),
            "official_fill_likelihood": self._algorithm_result_fill_likelihood(result),
            "diff_line_count": len(self._algorithm_diff_lines(base_source, candidate_source)) if candidate_source else 1000000,
            "rule": "within hard-gate/robust-score ties prefer fewer touched caps, lower product drawdown, fewer submitted orders, higher official-fill likelihood, then smaller diff",
        }

    def _algorithm_experiment_rank_key(self, item: Dict[str, Any]) -> tuple:
        tie = item.get("tie_breaker", {}) if isinstance(item.get("tie_breaker"), dict) else {}
        return (
            1 if bool(item.get("hard_gate_pass")) else 0,
            1 if item.get("status") == "completed" else 0,
            float(item.get("robust_score", float("-inf")) or float("-inf")),
            -int(tie.get("touched_cap_count", 1000000) or 0),
            -float(tie.get("max_product_drawdown", 1000000.0) or 0.0),
            -int(tie.get("submitted_order_count", 1000000) or 1000000),
            float(tie.get("official_fill_likelihood", 0.0) or 0.0),
            -int(tie.get("diff_line_count", 1000000) or 0),
            float(item.get("holdout_final_total_pnl", float("-inf")) or float("-inf")),
            str(item.get("label") or ""),
        )

    def _register_kept_algorithm_experiment_variants(
        self,
        session: SessionState,
        results: List[Dict[str, Any]],
        *,
        batch_id: str,
        summary_path: Path,
        base_source: str,
    ) -> List[Dict[str, Any]]:
        kept = [
            item
            for item in results
            if item.get("ratchet_decision") == "keep"
            and item.get("variant_key") != "baseline_current"
            and item.get("candidate_path")
        ]
        kept.sort(key=self._algorithm_experiment_rank_key, reverse=True)
        registered: List[Dict[str, Any]] = []
        records_to_prepend: List[CandidateRecord] = []
        for item in kept:
            source_path = Path(str(item.get("candidate_path")))
            if not source_path.exists() or not source_path.is_file():
                continue
            label = str(item.get("label") or source_path.stem)
            body = self._strip_candidate_headers_from_source(source_path.read_text())
            raw_metadata = candidate_metadata_for_path(source_path)
            run_rounds = {
                str(run.get("round"))
                for run in item.get("runs", [])
                if isinstance(run, dict) and run.get("round")
            }
            if run_rounds == {"ROUND_5"}:
                family = "round5"
            elif "ROUND_4" in run_rounds:
                family = "round4"
            else:
                family = "round3"
            metadata = {
                **raw_metadata,
                "recipe": raw_metadata.get("recipe") or "agent_algorithm_autoresearch",
                "family": family,
                "product_family": family,
                "kind": "algorithm_autoresearch_experiment",
                "source": "algorithm_autoresearch",
                "algorithm_autoresearch_batch_id": batch_id,
                "algorithm_autoresearch_artifact_path": str(summary_path),
                "variant_key": item.get("variant_key"),
                "source_kind": item.get("source_kind"),
                "thesis": item.get("thesis"),
                "modifications": list(item.get("modifications") or []),
                "algorithm_rounds": self._dedupe([str(run.get("round")) for run in item.get("runs", []) if isinstance(run, dict) and run.get("round")]),
                "algorithm_metrics": {
                    "robust_score": item.get("robust_score"),
                    "improvement_vs_baseline": item.get("improvement_vs_baseline"),
                    "primary_final_total_pnl": item.get("primary_final_total_pnl"),
                    "holdout_final_total_pnl": item.get("holdout_final_total_pnl"),
                    "max_day_drawdown": item.get("max_day_drawdown"),
                    "max_day_drawdown_delta_vs_baseline": item.get("max_day_drawdown_delta_vs_baseline"),
                    "tie_breaker": item.get("tie_breaker", {}),
                },
            }
            metadata = self._algorithm_variant_behavior_metadata(
                label=label,
                metadata=metadata,
                base_source=base_source,
                candidate_source=body,
            )
            metadata["promotion"] = {
                "decision": "wait_official",
                "reasons": [
                    "algorithm_autoresearch_keep",
                    "hard_gate_pass",
                    str(item.get("ratchet_keep_reason") or "positive_robust_score_delta"),
                    "needs_official_fill_proof",
                ],
                "checks": {
                    "hard_gate_pass": bool(item.get("hard_gate_pass")),
                    "holdout_pass": bool(item.get("holdout_pass")),
                    "improvement_vs_baseline": item.get("improvement_vs_baseline"),
                    "trader_data_len_ok": bool(item.get("trader_data_len_ok")),
                },
            }
            target_path = generated_candidate_path_for_label(label)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            serialized = candidate_label_header(label) + candidate_metadata_header(metadata) + body
            target_path.write_text(serialized)
            compile(serialized, str(target_path), "exec")
            code_hash = sha256_file(target_path)
            spec = CandidateSpec(
                label=label,
                path=str(target_path),
                thesis=str(item.get("thesis") or label),
                kind="algorithm_autoresearch_experiment",
                product_family=family,
                source="algorithm_autoresearch",
            )
            self.candidate_registry[label] = spec
            record = self._algorithm_experiment_candidate_record(
                label,
                target_path,
                item,
                metadata,
                code_hash=code_hash,
            )
            records_to_prepend.append(record)
            registered.append(
                {
                    "candidate_label": label,
                    "candidate_path": str(target_path),
                    "candidate_code_hash": code_hash,
                    "candidate_canonical_source_hash": self._canonical_python_source_hash(target_path),
                    "semantic_fingerprint": metadata.get("semantic_fingerprint"),
                    "clone_cluster_id": metadata.get("clone_cluster_id"),
                    "tie_breaker": item.get("tie_breaker", {}),
                }
            )
        if registered:
            registered_labels = {record.label for record in records_to_prepend}
            session.candidate_frontier = records_to_prepend + [
                candidate for candidate in session.candidate_frontier if candidate.label not in registered_labels
            ]
            generated_batch_id = f"algo_exp_{batch_id}"
            if not any(str(batch.get("batch_id") or "") == generated_batch_id for batch in session.generated_batches):
                session.generated_batches.append(
                    {
                        "batch_id": generated_batch_id,
                        "batch_role": "algorithm_autoresearch_registration",
                        "focus_family": self._session_focus_family(session),
                        "candidate_labels": [item["candidate_label"] for item in registered],
                        "eligible_candidate_labels": [item["candidate_label"] for item in registered],
                        "proposals": registered,
                        "semantic_fingerprints": self._dedupe(
                            [
                                str(item.get("semantic_fingerprint") or "")
                                for item in registered
                                if item.get("semantic_fingerprint")
                            ]
                        ),
                        "clone_cluster_ids": self._dedupe(
                            [
                                str(item.get("clone_cluster_id") or "")
                                for item in registered
                                if item.get("clone_cluster_id")
                            ]
                        ),
                        "source_artifact_path": str(summary_path),
                        "generated_at": utc_now_iso(),
                    }
                )
            session.evidence_snapshots["algorithm_autoresearch_registered_candidates"] = {
                "batch_id": batch_id,
                "candidate_count": len(registered),
                "candidate_labels": [item["candidate_label"] for item in registered],
                "registered_candidates": registered,
                "source_artifact_path": str(summary_path),
                "generated_at": utc_now_iso(),
            }
        return registered

    def _algorithm_experiment_candidate_record(
        self,
        label: str,
        candidate_path: Path,
        result: Dict[str, Any],
        metadata: Dict[str, Any],
        *,
        code_hash: str,
    ) -> CandidateRecord:
        candidate_id = f"algo_{sha256_text(label)[:12]}"
        edge = self._optional_float(result.get("primary_final_total_pnl"))
        improvement = self._optional_float(result.get("improvement_vs_baseline"))
        risks = [
            "local replay evidence only",
            "candidate-bound official rerun required before live patch",
        ]
        if metadata.get("product_family") == "round4":
            risks.append("Round 4 official fill transfer may differ from local queue replay")
        return CandidateRecord(
            candidate_id=candidate_id,
            label=label,
            name=label.replace("_", " "),
            hypothesis=str(result.get("thesis") or metadata.get("thesis") or label),
            candidate_path=str(candidate_path),
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="not_run",
            estimated_edge=edge,
            diversification_score=None,
            confidence=0.70 if bool(result.get("hard_gate_pass")) and (improvement or 0.0) > 0.0 else 0.35,
            main_risks=risks,
            evidence_summary=(
                f"Algorithm experiment kept: score={result.get('robust_score')} "
                f"delta={result.get('improvement_vs_baseline')} holdout={result.get('holdout_final_total_pnl')}."
            ),
            metadata={
                **metadata,
                "candidate_code_hash": code_hash,
                "fresh_metrics": {
                    "min_median_total_pnl_delta": improvement,
                    "min_q1_total_pnl_delta": improvement,
                    "worst_median_max_drawdown_delta": result.get("max_day_drawdown_delta_vs_baseline"),
                },
                "round_aware": {"verdict": "self_check_pass", "source": "algorithm_autoresearch_replay"},
                "holdout_required": True,
                "holdout_round_aware": {"holdout_pass": bool(result.get("holdout_pass"))},
            },
        )

    def _apply_unified_diff_to_text(self, base_source: str, patch_text: str) -> str:
        base_lines = base_source.splitlines(keepends=True)
        patch_lines = patch_text.splitlines(keepends=True)
        result: List[str] = []
        base_index = 0
        patch_index = 0
        saw_hunk = False
        while patch_index < len(patch_lines):
            line = patch_lines[patch_index]
            if not line.startswith("@@"):
                patch_index += 1
                continue
            saw_hunk = True
            header_parts = line.split()
            if not re.match(r"^@@\s+-\d+(?:,\d+)?\s+\+\d+(?:,\d+)?\s+@@", line.strip()):
                raise ValueError(
                    "Unified diff hunk headers must be line-numbered like "
                    f"`@@ -12,3 +12,4 @@`; got {line.strip()!r}"
                )
            if len(header_parts) < 3 or not header_parts[1].startswith("-") or not header_parts[2].startswith("+"):
                raise ValueError(f"Unsupported unified diff hunk header: {line.strip()}")
            old_range = header_parts[1][1:]
            old_start = int(old_range.split(",", 1)[0])
            hunk_base_index = max(0, old_start - 1)
            if hunk_base_index < base_index:
                raise ValueError("Unified diff hunks overlap or are out of order")
            result.extend(base_lines[base_index:hunk_base_index])
            base_index = hunk_base_index
            patch_index += 1
            while patch_index < len(patch_lines) and not patch_lines[patch_index].startswith("@@"):
                hunk_line = patch_lines[patch_index]
                if hunk_line.startswith("\\"):
                    patch_index += 1
                    continue
                if not hunk_line:
                    patch_index += 1
                    continue
                tag = hunk_line[0]
                payload = hunk_line[1:]
                if tag == " ":
                    if base_index >= len(base_lines) or base_lines[base_index].rstrip("\r\n") != payload.rstrip("\r\n"):
                        raise ValueError("Unified diff context does not match base source")
                    result.append(base_lines[base_index])
                    base_index += 1
                elif tag == "-":
                    if base_index >= len(base_lines) or base_lines[base_index].rstrip("\r\n") != payload.rstrip("\r\n"):
                        raise ValueError("Unified diff removal does not match base source")
                    base_index += 1
                elif tag == "+":
                    result.append(payload)
                else:
                    raise ValueError(f"Unsupported unified diff line: {hunk_line.rstrip()}")
                patch_index += 1
        if not saw_hunk:
            raise ValueError("Unified diff contains no hunks")
        result.extend(base_lines[base_index:])
        return "".join(result)

    def _apply_unified_diff_to_text_by_search(self, base_source: str, patch_text: str) -> str:
        lines = base_source.splitlines(keepends=True)
        patch_lines = patch_text.splitlines(keepends=True)
        patch_index = 0
        saw_hunk = False
        while patch_index < len(patch_lines):
            line = patch_lines[patch_index]
            if not line.startswith("@@"):
                patch_index += 1
                continue
            saw_hunk = True
            patch_index += 1
            old_block: List[str] = []
            new_block: List[str] = []
            while patch_index < len(patch_lines) and not patch_lines[patch_index].startswith("@@"):
                hunk_line = patch_lines[patch_index]
                patch_index += 1
                if hunk_line.startswith("\\") or not hunk_line:
                    continue
                tag = hunk_line[0]
                payload = hunk_line[1:]
                if tag == " ":
                    old_block.append(payload)
                    new_block.append(payload)
                elif tag == "-":
                    old_block.append(payload)
                elif tag == "+":
                    new_block.append(payload)
                else:
                    raise ValueError(f"Unsupported unified diff line: {hunk_line.rstrip()}")
            if not old_block:
                raise ValueError("Unified diff fallback cannot anchor a pure insertion hunk")
            matches: List[int] = []
            old_norm = [item.rstrip("\r\n") for item in old_block]
            width = len(old_block)
            for index in range(0, len(lines) - width + 1):
                if [item.rstrip("\r\n") for item in lines[index : index + width]] == old_norm:
                    matches.append(index)
            if len(matches) != 1:
                raise ValueError(
                    "Unified diff fallback requires one exact searchable old block; "
                    f"found {len(matches)} matches"
                )
            start = matches[0]
            lines = lines[:start] + new_block + lines[start + width :]
        if not saw_hunk:
            raise ValueError("Unified diff contains no hunks")
        return "".join(lines)

    def _algorithm_experiment_ratchet_decision(
        self,
        result: Dict[str, Any],
        baseline: Optional[Dict[str, Any]] = None,
    ) -> str:
        if result.get("variant_key") == "baseline_current":
            return "baseline"
        if (
            result.get("status") == "completed"
            and bool(result.get("hard_gate_pass"))
            and float(result.get("improvement_vs_baseline", 0.0) or 0.0) > 0.0
        ):
            result["ratchet_keep_reason"] = "positive_robust_score_delta"
            return "keep"
        if self._algorithm_experiment_is_safer_equivalent(result, baseline):
            result["ratchet_keep_reason"] = "safer_equivalent_fewer_orders"
            return "keep"
        return "discard"

    def _algorithm_experiment_is_safer_equivalent(
        self,
        result: Dict[str, Any],
        baseline: Optional[Dict[str, Any]],
    ) -> bool:
        if not isinstance(baseline, dict) or not baseline:
            return False
        if result.get("variant_key") == "baseline_current":
            return False
        if result.get("status") != "completed" or not bool(result.get("hard_gate_pass")):
            return False
        result_score = float(result.get("robust_score", float("-inf")) or float("-inf"))
        baseline_score = float(baseline.get("robust_score", float("-inf")) or float("-inf"))
        if result_score < baseline_score - 0.001:
            return False
        result_drawdown = float(result.get("max_day_drawdown", 0.0) or 0.0)
        baseline_drawdown = float(baseline.get("max_day_drawdown", result_drawdown) or result_drawdown)
        if result_drawdown > baseline_drawdown + 0.001:
            return False
        result_orders = self._algorithm_result_submitted_order_count(result)
        baseline_orders = self._algorithm_result_submitted_order_count(baseline)
        if result_orders is None or baseline_orders is None:
            return False
        return result_orders < baseline_orders

    def _algorithm_experiment_ratchet(
        self,
        best: Dict[str, Any],
        results: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        kept = [
            item
            for item in results
            if item.get("ratchet_decision") == "keep" and item.get("variant_key") != "baseline_current"
        ]
        discarded = [
            item
            for item in results
            if item.get("ratchet_decision") == "discard" and item.get("variant_key") != "baseline_current"
        ]
        keep_best = bool(best) and best.get("ratchet_decision") == "keep"
        return {
            "ratchet_kind": "karpathy_keep_discard_v1",
            "metric": "robust_score_vs_baseline",
            "best_decision": "keep" if keep_best else "discard",
            "best_keep_reason": str(best.get("ratchet_keep_reason") or "") if keep_best else "",
            "kept_variant_count": len(kept),
            "discarded_variant_count": len(discarded),
            "kept_variant_labels": [str(item.get("label") or "") for item in kept],
            "discarded_variant_labels": [str(item.get("label") or "") for item in discarded],
            "best_variant_label": str(best.get("label") or "") if best else None,
            "best_variant_path": str(best.get("candidate_path") or "") if keep_best else None,
            "rule": "keep completed non-baseline variants that pass hard gates and either improve baseline robust_score or tie it as a safer equivalent with fewer submitted orders",
            "tie_breaker_rule": (
                "within equal gate/score groups prefer fewer touched caps, lower product drawdown, "
                "fewer submitted orders, higher official-fill likelihood, and smaller diffs"
            ),
        }

    def _algorithm_experiment_replay_script(self, round_number: int) -> Path:
        value = int(round_number)
        if value == 5:
            return SCRIPTS / "round5_replay.py"
        if value == 4:
            return SCRIPTS / "round4_replay.py"
        if value == 3:
            return SCRIPTS / "round3_replay.py"
        raise ValueError(f"Unsupported algorithm experiment round: {round_number}")

    def _algorithm_experiment_run_replay(
        self,
        candidate_path: Path,
        output_path: Path,
        *,
        round_number: int,
        days: List[int],
        split_name: str,
        timeout_seconds: float,
        queue_share: float,
        timestamp_max: int,
        market_trade_lag: int,
        deep_pair_proxy_fills: bool,
    ) -> Dict[str, Any]:
        script = self._algorithm_experiment_replay_script(round_number)
        command = [
            sys.executable,
            str(script),
            "--candidate",
            str(candidate_path),
            "--round",
            str(int(round_number)),
            "--days",
            *[str(day) for day in days],
            "--timestamp-max",
            str(timestamp_max),
            "--passive",
            "--queue-share",
            str(queue_share),
            "--output",
            str(output_path),
            "--quiet",
        ]
        if int(round_number) in {4, 5}:
            command.extend(["--market-trade-lag", str(market_trade_lag)])
        if int(round_number) == 4:
            if deep_pair_proxy_fills:
                command.append("--deep-pair-proxy-fills")
        self._run_command(command, timeout_seconds=timeout_seconds)
        payload = json.loads(output_path.read_text())
        aggregate = payload.get("aggregate", {}) if isinstance(payload, dict) else {}
        return {
            "round": f"ROUND_{int(round_number)}",
            "split": split_name,
            "days": days,
            "artifact_path": str(output_path),
            "command": command,
            "aggregate": aggregate,
            "final_total_pnl": float(aggregate.get("final_total_pnl", 0.0) or 0.0),
            "max_day_drawdown": float(aggregate.get("max_day_drawdown", 0.0) or 0.0),
            "sharpe_proxy": float(aggregate.get("sharpe_proxy", 0.0) or 0.0),
            "sortino_proxy": float(aggregate.get("sortino_proxy", 0.0) or 0.0),
            "limit_violations": float(aggregate.get("limit_violations", 0.0) or 0.0),
            "max_trader_data_len": int(aggregate.get("max_trader_data_len", 0) or 0),
            "product_pnl": dict(aggregate.get("product_pnl", {}) if isinstance(aggregate.get("product_pnl"), dict) else {}),
            "product_max_drawdown": dict(
                aggregate.get("product_max_drawdown", {}) if isinstance(aggregate.get("product_max_drawdown"), dict) else {}
            ),
            "max_abs_position": dict(aggregate.get("max_abs_position", {}) if isinstance(aggregate.get("max_abs_position"), dict) else {}),
            "fill_qty": dict(aggregate.get("fill_qty", {}) if isinstance(aggregate.get("fill_qty"), dict) else {}),
            "end_position": dict(aggregate.get("end_position", {}) if isinstance(aggregate.get("end_position"), dict) else {}),
            "end_position_abs_sum": dict(
                aggregate.get("end_position_abs_sum", {}) if isinstance(aggregate.get("end_position_abs_sum"), dict) else {}
            ),
            "end_position_day_count": dict(
                aggregate.get("end_position_day_count", {}) if isinstance(aggregate.get("end_position_day_count"), dict) else {}
            ),
        }

    def _algorithm_experiment_score_result(
        self,
        result: Dict[str, Any],
        *,
        trader_data_internal_safety_threshold: Optional[int] = None,
    ) -> Dict[str, Any]:
        trader_data_threshold = int(
            trader_data_internal_safety_threshold
            if trader_data_internal_safety_threshold is not None
            else self._trader_data_internal_safety_threshold()
        )
        gate_metadata = self._trader_data_gate_metadata(trader_data_threshold)
        runs = [run for run in result.get("runs", []) if isinstance(run, dict)]
        if not runs:
            return {
                "robust_score": -1000000.0,
                "holdout_pass": False,
                "primary_final_total_pnl": 0.0,
                "mean_sharpe_proxy": 0.0,
                "mean_sortino_proxy": 0.0,
                "max_day_drawdown": 0.0,
                **gate_metadata,
                "score_reasons": ["no_completed_replay_runs"],
            }
        pnl = sum(float(run.get("final_total_pnl", 0.0) or 0.0) for run in runs)
        sharpe_values = [float(run.get("sharpe_proxy", 0.0) or 0.0) for run in runs]
        sortino_values = [float(run.get("sortino_proxy", 0.0) or 0.0) for run in runs]
        mean_sharpe = sum(sharpe_values) / max(1, len(sharpe_values))
        mean_sortino = sum(sortino_values) / max(1, len(sortino_values))
        max_drawdown = max(float(run.get("max_day_drawdown", 0.0) or 0.0) for run in runs)
        limit_violations = sum(float(run.get("limit_violations", 0.0) or 0.0) for run in runs)
        max_trader_data_len = max(int(run.get("max_trader_data_len", 0) or 0) for run in runs)
        holdout_runs = [run for run in runs if run.get("split") == "holdout"]
        holdout_pnl = sum(float(run.get("final_total_pnl", 0.0) or 0.0) for run in holdout_runs)
        holdout_drawdown = max((float(run.get("max_day_drawdown", 0.0) or 0.0) for run in holdout_runs), default=0.0)
        product_holdout_gate = self._algorithm_experiment_product_holdout_gate(holdout_runs)
        round5_runs = [run for run in runs if str(run.get("round") or "").upper() == "ROUND_5"]
        round5_only = bool(round5_runs) and all(str(run.get("round") or "").upper() == "ROUND_5" for run in runs)
        holdout_drawdown_limit = 40000.0 if round5_only else 90.0
        holdout_pnl_floor = 0.0 if round5_only else -20.0
        round4_runs = [
            {"name": str(run.get("split") or f"run_{index}"), "aggregate": run.get("aggregate", {})}
            for index, run in enumerate(runs, start=1)
            if str(run.get("round") or "").upper() == "ROUND_4"
        ]
        round4_fill_posterior = self._round4_calibrated_fill_posterior(round4_runs) if round4_runs else {}
        round4_fill_posterior_pass = (not round4_runs) or bool(round4_fill_posterior.get("pass"))
        holdout_pass = (
            bool(holdout_runs)
            and limit_violations == 0.0
            and max_trader_data_len < trader_data_threshold
            and holdout_drawdown <= holdout_drawdown_limit
            and holdout_pnl >= holdout_pnl_floor
            and bool(product_holdout_gate.get("pass"))
            and round4_fill_posterior_pass
        )
        hard_gate_pass = holdout_pass
        score = pnl + 90.0 * mean_sharpe + 90.0 * mean_sortino - 1.5 * max_drawdown
        score += 0.5 * holdout_pnl if holdout_pnl >= 0.0 else 2.0 * holdout_pnl
        score -= 500.0 * limit_violations
        if max_trader_data_len >= trader_data_threshold:
            score -= 350.0
        if not holdout_pass:
            score -= 250.0
        if not product_holdout_gate.get("pass"):
            score -= 300.0
        if round4_runs and not round4_fill_posterior_pass:
            score -= 250.0
            fill_scale = float(round4_fill_posterior.get("fill_scale_vs_qshare", 0.0) or 0.0)
            if fill_scale < 0.10:
                score -= 150.0
        open_inventory_rows = [
            row
            for row in product_holdout_gate.get("product_metric_rows", [])
            if isinstance(row, dict)
            and row.get("open_position")
            and (row.get("one_sided_open_fill") or "open_position_negative_pnl" in row.get("failure_reasons", []))
        ]
        if open_inventory_rows:
            score -= 150.0 * len(open_inventory_rows)
        reasons = ["pnl_sharpe_sortino_drawdown_score"]
        if holdout_pass:
            reasons.append("holdout_safety_pass")
        else:
            reasons.append("holdout_safety_fail")
        if product_holdout_gate.get("pass"):
            reasons.append("per_product_holdout_pass")
        else:
            reasons.append("per_product_holdout_fail")
        if round4_runs:
            reasons.append("round4_official_fill_posterior_pass" if round4_fill_posterior_pass else "round4_official_fill_posterior_fail")
        if max_trader_data_len < trader_data_threshold:
            reasons.append("internal_trader_data_safety_pass")
        else:
            reasons.append("internal_trader_data_safety_fail")
        if open_inventory_rows:
            reasons.append("open_inventory_translation_risk")
        return {
            "robust_score": round(score, 3),
            "holdout_pass": holdout_pass,
            "hard_gate_pass": hard_gate_pass,
            "primary_final_total_pnl": round(pnl, 3),
            "holdout_final_total_pnl": round(holdout_pnl, 3),
            "mean_sharpe_proxy": round(mean_sharpe, 6),
            "mean_sortino_proxy": round(mean_sortino, 6),
            "max_day_drawdown": round(max_drawdown, 3),
            "limit_violations": limit_violations,
            "max_trader_data_len": max_trader_data_len,
            "trader_data_len_ok": max_trader_data_len < trader_data_threshold,
            **gate_metadata,
            "per_round_product_holdout": product_holdout_gate,
            "holdout_drawdown_limit": holdout_drawdown_limit,
            "holdout_pnl_floor": holdout_pnl_floor,
            "round4_official_fill_posterior": round4_fill_posterior,
            "score_reasons": reasons,
        }

    def _algorithm_experiment_product_holdout_gate(self, holdout_runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        rows: List[Dict[str, Any]] = []
        all_pass = bool(holdout_runs)
        for run in holdout_runs:
            round_name = str(run.get("round") or "")
            if round_name == "ROUND_5":
                drawdown_limit = 15000.0
                pnl_floor = -500.0
            else:
                drawdown_limit = 70.0 if round_name == "ROUND_3" else 80.0
                pnl_floor = -20.0
            product_pnl = run.get("product_pnl", {}) if isinstance(run.get("product_pnl"), dict) else {}
            product_drawdown = run.get("product_max_drawdown", {}) if isinstance(run.get("product_max_drawdown"), dict) else {}
            max_position = run.get("max_abs_position", {}) if isinstance(run.get("max_abs_position"), dict) else {}
            fill_qty = run.get("fill_qty", {}) if isinstance(run.get("fill_qty"), dict) else {}
            end_position = run.get("end_position", {}) if isinstance(run.get("end_position"), dict) else {}
            end_position_abs_sum = (
                run.get("end_position_abs_sum", {}) if isinstance(run.get("end_position_abs_sum"), dict) else {}
            )
            end_position_day_count = (
                run.get("end_position_day_count", {}) if isinstance(run.get("end_position_day_count"), dict) else {}
            )
            products = sorted(
                set(product_pnl)
                | set(product_drawdown)
                | {product for product, value in max_position.items() if int(value or 0) != 0}
                | {product for product, value in fill_qty.items() if float(value or 0.0) != 0.0}
                | {product for product, value in end_position.items() if int(value or 0) != 0}
                | {product for product, value in end_position_abs_sum.items() if float(value or 0.0) != 0.0}
            )
            metrics_present = bool(product_pnl)
            if not metrics_present:
                all_pass = False
            for product in products:
                pnl = float(product_pnl.get(product, 0.0) or 0.0)
                drawdown = float(product_drawdown.get(product, 0.0) or 0.0)
                max_abs = abs(int(max_position.get(product, 0) or 0))
                fills = float(fill_qty.get(product, 0.0) or 0.0)
                end_net = int(end_position.get(product, 0) or 0)
                raw_end_abs = float(end_position_abs_sum.get(product, 0.0) or 0.0)
                end_abs = raw_end_abs if raw_end_abs > 0.0 else float(abs(end_net))
                end_days = int(end_position_day_count.get(product, 0) or 0)
                active = max_abs > 0 or abs(pnl) > 0.0 or drawdown > 0.0 or fills > 0.0 or end_abs > 0.0
                open_position = end_abs > 0.0
                one_sided_open_fill = bool(open_position and fills <= end_abs + 1e-9)
                failure_reasons: List[str] = []
                if active and pnl < pnl_floor:
                    failure_reasons.append("product_pnl_below_floor")
                if active and drawdown > drawdown_limit:
                    failure_reasons.append("product_drawdown_above_limit")
                if active and open_position and pnl < 0.0:
                    failure_reasons.append("open_position_negative_pnl")
                if active and one_sided_open_fill:
                    failure_reasons.append("single_fill_open_inventory")
                passed = not failure_reasons
                if not passed:
                    all_pass = False
                rows.append(
                    {
                        "round": round_name,
                        "split": run.get("split"),
                        "product": product,
                        "active": active,
                        "final_total_pnl": round(pnl, 3),
                        "max_drawdown": round(drawdown, 3),
                        "max_abs_position": max_abs,
                        "fill_qty": round(fills, 3),
                        "end_position": end_net,
                        "end_position_abs_sum": round(end_abs, 3),
                        "end_position_day_count": end_days,
                        "open_position": open_position,
                        "one_sided_open_fill": one_sided_open_fill,
                        "pnl_floor": pnl_floor,
                        "drawdown_limit": drawdown_limit,
                        "failure_reasons": failure_reasons,
                        "pass": passed,
                    }
                )
        return {
            "gate_kind": "per_round_product_holdout_v1",
            "pass": all_pass,
            "holdout_run_count": len(holdout_runs),
            "product_metric_rows": rows,
            "failed_rows": [row for row in rows if not row.get("pass")],
        }

    def _algorithm_experiment_summary(
        self,
        best: Dict[str, Any],
        baseline: Optional[Dict[str, Any]],
        stopped_reason: str,
    ) -> str:
        if not best:
            return f"Algorithm autoresearch experiments finished with no variants; stopped_reason={stopped_reason}."
        improvement = best.get("improvement_vs_baseline") if isinstance(best, dict) else None
        improvement_text = f"{float(improvement):.3f}" if improvement is not None else "unavailable"
        return (
            f"Algorithm autoresearch best={best.get('label')} score={float(best.get('robust_score', 0.0) or 0.0):.3f} "
            f"improvement_vs_baseline={improvement_text} pnl={float(best.get('primary_final_total_pnl', 0.0) or 0.0):.1f} "
            f"sharpe={float(best.get('mean_sharpe_proxy', 0.0) or 0.0):.4f} "
            f"sortino={float(best.get('mean_sortino_proxy', 0.0) or 0.0):.4f} "
            f"dd={float(best.get('max_day_drawdown', 0.0) or 0.0):.1f}; stopped_reason={stopped_reason}."
        )

    def _round4_counterparty_policy(self) -> Dict[str, Any]:
        return {
            "policy_kind": "round4_counterparty_identity_v1",
            "round3_transfer": "Round 3 product/surface/replay priors remain useful, but are not sufficient for promotion.",
            "required_live_inputs": ["Trade.buyer", "Trade.seller", "market_trades lagged by at least one tick"],
            "required_research_checks": [
                "counterparty tags present in historical trades",
                "candidate preserves lagged market_trades to avoid same-tick leakage",
                "replay reports product PnL, fill qty, counterparties, final positions, and drawdown",
                "counterparty-conditioned features are proof-gated before increasing live inventory",
            ],
            "high_value_participants": ["Mark 38", "Mark 22", "Mark 55", "Mark 49", "Mark 01", "Mark 14", "Mark 67"],
            "known_risks": [
                "Round 4 hidden/replacement fills can differ from local proxy fills",
                "same-tick counterparty prints are leakage unless replay is explicitly lagged",
                "aggregate PnL can hide product-specific cliff risk",
            ],
        }

    def _round4_counterparty_context(self) -> Dict[str, Any]:
        root = DEFAULT_ROUND4_ROOT
        participants: Dict[str, int] = {}
        pairs: Dict[str, int] = {}
        products: Dict[str, Dict[str, Any]] = {}
        file_count = 0
        trade_count = 0
        for path in sorted(root.glob("trades_round_4_day_*.csv")):
            file_count += 1
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle, delimiter=";")
                for row in reader:
                    product = str(row.get("symbol") or row.get("product") or "")
                    buyer = str(row.get("buyer") or "")
                    seller = str(row.get("seller") or "")
                    if not product:
                        continue
                    trade_count += 1
                    bucket = products.setdefault(product, {"trade_count": 0, "counterparty_trade_count": 0})
                    bucket["trade_count"] += 1
                    if buyer:
                        participants[buyer] = participants.get(buyer, 0) + 1
                    if seller:
                        participants[seller] = participants.get(seller, 0) + 1
                    if buyer or seller:
                        bucket["counterparty_trade_count"] += 1
                    if buyer and seller:
                        key = f"{buyer}->{seller}"
                        pairs[key] = pairs.get(key, 0) + 1
        return {
            "context_kind": "round4_counterparty_context",
            "round_root": str(root),
            "trade_file_count": file_count,
            "trade_count": trade_count,
            "counterparty_present": bool(participants),
            "participant_count": len(participants),
            "top_participants": [
                {"participant": name, "trade_count": count}
                for name, count in sorted(participants.items(), key=lambda item: (-item[1], item[0]))[:12]
            ],
            "top_pairs": [
                {"pair": name, "trade_count": count}
                for name, count in sorted(pairs.items(), key=lambda item: (-item[1], item[0]))[:12]
            ],
            "products": products,
            "policy": self._round4_counterparty_policy(),
        }

    def _round4_replay_gate(
        self,
        runs: List[Dict[str, Any]],
        counterparty_context: Dict[str, Any],
        *,
        market_trade_lag: int,
        deep_pair_proxy_fills: bool = False,
        trader_data_internal_safety_threshold: Optional[int] = None,
        official_fill_posterior: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        trader_data_threshold = int(
            trader_data_internal_safety_threshold
            if trader_data_internal_safety_threshold is not None
            else self._trader_data_internal_safety_threshold()
        )
        by_name = {str(run.get("name")): run.get("aggregate", {}) for run in runs}
        max_trader_data_len = max(
            (int(run.get("aggregate", {}).get("max_trader_data_len", 0) or 0) for run in runs),
            default=0,
        )
        max_positions: Dict[str, int] = {}
        for aggregate in by_name.values():
            for product, value in aggregate.get("max_abs_position", {}).items():
                max_positions[product] = max(int(max_positions.get(product, 0)), int(value))
        product_drawdowns: Dict[str, float] = {}
        for aggregate in by_name.values():
            for product, value in aggregate.get("product_max_drawdown", {}).items():
                product_drawdowns[product] = max(float(product_drawdowns.get(product, 0.0)), float(value or 0.0))
        q25 = by_name.get("q25", {})
        day3 = by_name.get("day3_q25", {})
        checks = {
            "counterparty_tags_present": bool(counterparty_context.get("counterparty_present")),
            "market_trades_lagged": market_trade_lag >= 1,
            "limit_violations_zero": all(float(run.get("aggregate", {}).get("limit_violations", 0.0)) == 0.0 for run in runs),
            "trader_data_len_ok": max_trader_data_len < trader_data_threshold,
            "product_drawdown_ok": all(value <= 90.0 for value in product_drawdowns.values()),
        }
        if q25:
            checks["q25_nonnegative"] = float(q25.get("final_total_pnl", 0.0) or 0.0) >= 0.0
            checks["q25_drawdown_ok"] = float(q25.get("max_day_drawdown", 0.0) or 0.0) <= 90.0
        if day3:
            checks["day3_holdout_drawdown_ok"] = float(day3.get("max_day_drawdown", 0.0) or 0.0) <= 80.0
            day3_product_holdout = self._algorithm_experiment_product_holdout_gate(
                [
                    {
                        "round": "ROUND_4",
                        "split": "holdout",
                        "product_pnl": day3.get("product_pnl", {}),
                        "product_max_drawdown": day3.get("product_max_drawdown", {}),
                        "max_abs_position": day3.get("max_abs_position", {}),
                        "fill_qty": day3.get("fill_qty", {}),
                        "end_position": day3.get("end_position", {}),
                        "end_position_abs_sum": day3.get("end_position_abs_sum", {}),
                        "end_position_day_count": day3.get("end_position_day_count", {}),
                    }
                ]
            )
            checks["day3_product_holdout_ok"] = bool(day3_product_holdout.get("pass"))
            checks["day3_open_inventory_ok"] = not any(
                row.get("open_position")
                and (
                    row.get("one_sided_open_fill")
                    or "open_position_negative_pnl" in row.get("failure_reasons", [])
                )
                for row in day3_product_holdout.get("product_metric_rows", [])
                if isinstance(row, dict)
            )
        else:
            day3_product_holdout = {"gate_kind": "per_round_product_holdout_v1", "pass": False, "holdout_run_count": 0}
        if deep_pair_proxy_fills:
            checks["deep_pair_proxy_off_for_promotion"] = False
        calibrated = self._round4_calibrated_fill_posterior(runs)
        for name, value in calibrated.get("checks", {}).items():
            checks[f"calibrated_{name}"] = bool(value)
        record_posterior = self._round4_record_fill_posterior_check(day3 or q25, official_fill_posterior)
        if record_posterior.get("available"):
            checks["official_record_fill_posterior_ok"] = bool(record_posterior.get("pass"))
        gate_pass = all(checks.values())
        return {
            "checks": checks,
            "pass": gate_pass,
            **self._trader_data_gate_metadata(trader_data_threshold),
            "max_trader_data_len": max_trader_data_len,
            "promotion_scoring_deep_pair_proxy_fills": False,
            "proxy_scenario_only": bool(deep_pair_proxy_fills),
            "hard_safety_pass": all(
                value
                for key, value in checks.items()
                if key
                in {
                    "counterparty_tags_present",
                    "market_trades_lagged",
                    "limit_violations_zero",
                    "trader_data_len_ok",
                    "product_drawdown_ok",
                    "q25_drawdown_ok",
                    "day3_holdout_drawdown_ok",
                    "day3_product_holdout_ok",
                    "day3_open_inventory_ok",
                }
            ),
            "max_abs_position": max_positions,
            "product_max_drawdown": product_drawdowns,
            "per_round_product_holdout": day3_product_holdout,
            "calibrated_pass": bool(calibrated.get("pass")),
            "calibrated_fill_posterior": calibrated,
            "official_record_fill_posterior": record_posterior,
            "qshare_upside_scenarios": {
                name: {
                    "final_total_pnl": float(aggregate.get("final_total_pnl", 0.0) or 0.0),
                    "max_day_drawdown": float(aggregate.get("max_day_drawdown", 0.0) or 0.0),
                    "fill_qty": aggregate.get("fill_qty", {}),
                    "note": "scenario_only_not_promotion_gate",
                }
                for name, aggregate in by_name.items()
                if name.startswith("q")
            },
            "risk_adjusted": {
                name: {
                    "final_total_pnl": float(aggregate.get("final_total_pnl", 0.0) or 0.0),
                    "max_day_drawdown": float(aggregate.get("max_day_drawdown", 0.0) or 0.0),
                    "sharpe_proxy": float(aggregate.get("sharpe_proxy", 0.0) or 0.0),
                    "sortino_proxy": float(aggregate.get("sortino_proxy", 0.0) or 0.0),
                    "pnl_to_drawdown": float(aggregate.get("final_total_pnl", 0.0) or 0.0)
                    / max(1.0, float(aggregate.get("max_day_drawdown", 0.0) or 0.0)),
                }
                for name, aggregate in by_name.items()
            },
            "counterparty_context_summary": {
                "participant_count": counterparty_context.get("participant_count", 0),
                "top_participants": counterparty_context.get("top_participants", [])[:5],
                "top_pairs": counterparty_context.get("top_pairs", [])[:5],
            },
            "note": (
                "Round 4 replay gate treats counterparty identity and lagged market_trades as first-class safety requirements. "
                "deep_pair_proxy_fills=true is scenario evidence only, not promotion credit."
                if deep_pair_proxy_fills
                else "Round 4 replay gate treats counterparty identity and lagged market_trades as first-class safety requirements."
            ),
        }

    def _round4_record_fill_posterior_check(
        self,
        aggregate: Dict[str, Any],
        official_fill_posterior: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not isinstance(official_fill_posterior, dict) or not official_fill_posterior:
            return {"available": False, "pass": True, "reason": "no_candidate_bound_official_fill_posterior"}
        fill_qty = aggregate.get("fill_qty", {}) if isinstance(aggregate.get("fill_qty"), dict) else {}
        by_product = official_fill_posterior.get("by_product", {}) if isinstance(official_fill_posterior.get("by_product"), dict) else {}
        rows: List[Dict[str, Any]] = []
        all_pass = True
        for product, replay_qty_raw in sorted(fill_qty.items()):
            replay_qty = float(replay_qty_raw or 0.0)
            if replay_qty <= 0.0:
                continue
            bucket = by_product.get(product, {}) if isinstance(by_product.get(product), dict) else {}
            submitted = float(bucket.get("submitted_qty", 0.0) or 0.0)
            filled = float(bucket.get("filled_qty", 0.0) or 0.0)
            fill_rate = float(bucket.get("fill_rate", 0.0) or 0.0)
            passed = submitted > 0.0 and filled > 0.0 and fill_rate > 0.0
            if not passed:
                all_pass = False
            rows.append(
                {
                    "product": product,
                    "replay_fill_qty": replay_qty,
                    "official_submitted_qty": submitted,
                    "official_filled_qty": filled,
                    "official_fill_rate": fill_rate,
                    "pass": passed,
                }
            )
        return {
            "available": True,
            "pass": all_pass,
            "posterior_kind": official_fill_posterior.get("posterior_kind"),
            "audit_count": official_fill_posterior.get("audit_count"),
            "product_rows": rows,
            "failed_rows": [row for row in rows if not row.get("pass")],
        }

    def _round4_replay_summary(self, runs: List[Dict[str, Any]], gate: Dict[str, Any]) -> str:
        parts = []
        for run in runs:
            aggregate = run.get("aggregate", {})
            parts.append(
                f"{run.get('name')}: pnl={float(aggregate.get('final_total_pnl', 0.0)):.1f}, "
                f"dd={float(aggregate.get('max_day_drawdown', 0.0)):.1f}, "
                f"sh={float(aggregate.get('sharpe_proxy', 0.0)):.4f}, "
                f"lag={run.get('market_trade_lag')}"
            )
        verdict = "PASS" if gate.get("pass") else ("SAFETY_PASS_CALIBRATED_FAIL" if gate.get("hard_safety_pass") else "FAIL")
        return f"Round 4 replay batch {verdict}; " + "; ".join(parts)

    def _round3_compact_replay_run(self, run: Dict[str, Any]) -> Dict[str, Any]:
        compact = dict(run)
        aggregate = dict(compact.get("aggregate", {}))
        intent = aggregate.pop("order_intent_summary", {})
        if isinstance(intent, dict):
            overview = {
                "by_product": intent.get("by_product", {}),
                "by_likelihood": intent.get("by_likelihood", {}),
            }
            for key in (
                "calibration_source",
                "official_denominator_available",
                "official_denominator_reason",
                "proven_denominators",
                "passive_proof_blocker",
                "totals",
            ):
                if key in intent:
                    overview[key] = intent.get(key)
            aggregate["order_intent_overview"] = overview
        compact["aggregate"] = aggregate
        compact.pop("order_intent_summary", None)
        return compact

    def _cache_preflight_diff(self, preflight: Dict[str, Any]) -> Dict[str, Any]:
        checks = preflight.get("checks", []) if isinstance(preflight, dict) else []
        hits = [item for item in checks if isinstance(item, dict) and item.get("would_hit")]
        misses = [item for item in checks if isinstance(item, dict) and item.get("would_miss")]
        return {
            "hit_count": len(hits),
            "miss_count": len(misses),
            "would_hit_artifact_types": [str(item.get("artifact_type")) for item in hits],
            "would_miss_artifact_types": [str(item.get("artifact_type")) for item in misses],
            "miss_reasons": [
                {
                    "artifact_type": item.get("artifact_type"),
                    "reason": item.get("miss_reason"),
                    "cache_key": item.get("cache_key"),
                }
                for item in misses
            ],
            "would_skip_all_requested_subprocesses": bool(checks) and not misses,
        }

    def _build_cache_reuse_report(self, *, limit: int, session: Optional[SessionState] = None) -> Dict[str, Any]:
        entries = self._artifact_cache_entries()
        policy = self._cache_policy(session)
        now = datetime.now(timezone.utc)
        cache_rows: List[Dict[str, Any]] = []
        session_rows: Dict[str, Dict[str, Any]] = {}
        stale_entry_count = 0
        reclaimable_bytes = 0
        for entry in entries:
            metadata = entry.get("metadata", {}) if isinstance(entry.get("metadata"), dict) else {}
            validation = entry.get("validation", {}) if isinstance(entry.get("validation"), dict) else {}
            validation_state = str(validation.get("validation_state") or "baseline_missing")
            last_used_at = self._parse_cache_timestamp(entry.get("last_used_at"))
            expired = bool(
                last_used_at is not None
                and now - last_used_at > timedelta(days=int(policy["max_age_days"]))
            )
            stale_reason = None
            if not entry.get("metadata_exists") or not entry.get("artifact_exists"):
                stale_reason = "orphaned"
            elif validation_state in {"changed", "missing"}:
                stale_reason = f"invalid_{validation_state}"
            elif expired:
                stale_reason = "expired"
            stale = stale_reason is not None
            if stale:
                stale_entry_count += 1
                reclaimable_bytes += int(entry.get("size_bytes", 0))
            producer_session_id = str(metadata.get("producer_session_id") or "")
            consumers = metadata.get("consumer_sessions", {})
            if not isinstance(consumers, dict):
                consumers = {}
            consumer_rows = []
            for session_id, details in sorted(consumers.items()):
                detail = details if isinstance(details, dict) else {}
                hit_count = int(detail.get("hit_count", 0))
                consumer_rows.append(
                    {
                        "session_id": session_id,
                        "hit_count": hit_count,
                        "last_used_at": detail.get("last_used_at"),
                        "last_source_context": detail.get("last_source_context"),
                    }
                )
                session_row = session_rows.setdefault(
                    session_id,
                    {
                        "session_id": session_id,
                        "consumed_cache_keys": [],
                        "consumed_hit_count": 0,
                        "produced_cache_keys": [],
                    },
                )
                session_row["consumed_cache_keys"].append(str(entry.get("cache_key") or ""))
                session_row["consumed_hit_count"] += hit_count
            if producer_session_id:
                producer_row = session_rows.setdefault(
                    producer_session_id,
                    {
                        "session_id": producer_session_id,
                        "consumed_cache_keys": [],
                        "consumed_hit_count": 0,
                        "produced_cache_keys": [],
                    },
                )
                producer_row["produced_cache_keys"].append(str(entry.get("cache_key") or ""))
            cache_rows.append(
                {
                    "artifact_type": entry.get("artifact_type"),
                    "cache_key": entry.get("cache_key"),
                    "producer_session_id": producer_session_id or None,
                    "created_at": metadata.get("created_at"),
                    "last_used_at": metadata.get("last_used_at") or entry.get("last_used_at"),
                    "hit_count": int(metadata.get("hit_count", 0)),
                    "selected_candidate_count": int(metadata.get("selected_candidate_count", 0)),
                    "selected_candidates": list(metadata.get("selected_candidates", []))[:8],
                    "consumer_session_count": len(consumer_rows),
                    "consumer_sessions": consumer_rows,
                    "validation_state": validation_state,
                    "stale": stale,
                    "stale_reason": stale_reason,
                    "expired": expired,
                    "size_bytes": int(entry.get("size_bytes", 0)),
                }
            )
        ordered_sessions = []
        for row in session_rows.values():
            row["produced_cache_keys"] = self._dedupe([key for key in row["produced_cache_keys"] if key])
            row["consumed_cache_keys"] = self._dedupe([key for key in row["consumed_cache_keys"] if key])
            row["produced_count"] = len(row["produced_cache_keys"])
            row["consumed_cache_key_count"] = len(row["consumed_cache_keys"])
            ordered_sessions.append(row)
        cache_rows.sort(
            key=lambda item: (
                int(item.get("hit_count", 0)),
                int(item.get("consumer_session_count", 0)),
                str(item.get("last_used_at") or ""),
                str(item.get("cache_key") or ""),
            ),
            reverse=True,
        )
        ordered_sessions.sort(
            key=lambda item: (
                int(item.get("consumed_hit_count", 0)),
                int(item.get("produced_count", 0)),
                item["session_id"],
            ),
            reverse=True,
        )
        return {
            "generated_at": utc_now_iso(),
            "session_id": session.session_id if session is not None else None,
            "cache_policy": policy,
            "entry_count": len(cache_rows),
            "stale_entry_count": stale_entry_count,
            "reclaimable_bytes": reclaimable_bytes,
            "top_cache_entries": cache_rows[:limit],
            "session_reuse": ordered_sessions[:limit],
            "candidate_fingerprint_lineage": self._cache_candidate_lineage_graph(entries, limit=limit),
        }

    def _build_cache_observability_report(self, *, limit: int, session: Optional[SessionState] = None) -> Dict[str, Any]:
        entries = self._artifact_cache_entries()
        policy = self._cache_policy(session)
        now = datetime.now(timezone.utc)
        rows: List[Dict[str, Any]] = []
        totals = {
            "entry_count": 0,
            "valid_count": 0,
            "stale_count": 0,
            "orphaned_count": 0,
            "expired_count": 0,
            "changed_count": 0,
            "missing_count": 0,
            "total_size_bytes": 0,
            "reclaimable_bytes": 0,
        }
        for entry in entries:
            validation = entry.get("validation", {}) if isinstance(entry.get("validation"), dict) else {}
            validation_state = str(validation.get("validation_state") or "baseline_missing")
            orphaned = not entry.get("metadata_exists") or not entry.get("artifact_exists")
            last_used_at = self._parse_cache_timestamp(entry.get("last_used_at"))
            expired = bool(
                last_used_at is not None
                and now - last_used_at > timedelta(days=int(policy["max_age_days"]))
            )
            stale_reason = None
            if orphaned:
                stale_reason = "orphaned"
            elif validation_state in {"changed", "missing"}:
                stale_reason = f"invalid_{validation_state}"
            elif expired:
                stale_reason = "expired"
            size_bytes = int(entry.get("size_bytes", 0))
            totals["entry_count"] += 1
            totals["total_size_bytes"] += size_bytes
            if stale_reason:
                totals["stale_count"] += 1
                totals["reclaimable_bytes"] += size_bytes
            else:
                totals["valid_count"] += 1
            if orphaned:
                totals["orphaned_count"] += 1
            if expired:
                totals["expired_count"] += 1
            if validation_state == "changed":
                totals["changed_count"] += 1
            if validation_state == "missing":
                totals["missing_count"] += 1
            rows.append(
                {
                    "artifact_type": entry.get("artifact_type"),
                    "cache_key": entry.get("cache_key"),
                    "validation_state": validation_state,
                    "stale_reason": stale_reason,
                    "metadata_exists": bool(entry.get("metadata_exists")),
                    "artifact_exists": bool(entry.get("artifact_exists")),
                    "last_used_at": entry.get("last_used_at"),
                    "size_bytes": size_bytes,
                    "reclaimable": bool(stale_reason),
                }
            )
        rows.sort(key=lambda item: (bool(item.get("reclaimable")), int(item.get("size_bytes", 0))), reverse=True)
        return {
            "generated_at": utc_now_iso(),
            "session_id": session.session_id if session is not None else None,
            "cache_policy": policy,
            "totals": totals,
            "top_entries": rows[:limit],
            "candidate_fingerprint_lineage": self._cache_candidate_lineage_graph(entries, limit=limit),
        }

    def _cache_candidate_lineage_graph(self, entries: List[Dict[str, Any]], *, limit: int) -> Dict[str, Any]:
        fingerprint_nodes: Dict[str, Dict[str, Any]] = {}
        cache_edges: List[Dict[str, Any]] = []
        for entry in entries:
            metadata = entry.get("metadata", {}) if isinstance(entry.get("metadata"), dict) else {}
            cache_key = str(entry.get("cache_key") or "")
            artifact_type = str(entry.get("artifact_type") or "")
            for signature in metadata.get("candidate_signatures", []):
                if not isinstance(signature, dict):
                    continue
                fingerprint = str(signature.get("candidate_fingerprint") or "")
                if not fingerprint:
                    continue
                node = fingerprint_nodes.setdefault(
                    fingerprint,
                    {
                        "candidate_fingerprint": fingerprint,
                        "labels": [],
                        "semantic_fingerprints": [],
                        "cache_keys": [],
                        "artifact_types": [],
                    },
                )
                label = str(signature.get("label") or "")
                semantic = str(signature.get("semantic_fingerprint") or "")
                if label:
                    node["labels"].append(label)
                if semantic:
                    node["semantic_fingerprints"].append(semantic)
                if cache_key:
                    node["cache_keys"].append(cache_key)
                if artifact_type:
                    node["artifact_types"].append(artifact_type)
                cache_edges.append(
                    {
                        "candidate_fingerprint": fingerprint,
                        "label": label,
                        "cache_key": cache_key,
                        "artifact_type": artifact_type,
                    }
                )
        nodes = []
        for node in fingerprint_nodes.values():
            node["labels"] = self._dedupe(node["labels"])
            node["semantic_fingerprints"] = self._dedupe(node["semantic_fingerprints"])
            node["cache_keys"] = self._dedupe(node["cache_keys"])
            node["artifact_types"] = self._dedupe(node["artifact_types"])
            node["cache_key_count"] = len(node["cache_keys"])
            nodes.append(node)
        nodes.sort(key=lambda item: (int(item.get("cache_key_count", 0)), item.get("candidate_fingerprint", "")), reverse=True)
        cache_edges.sort(key=lambda item: (item.get("candidate_fingerprint", ""), item.get("cache_key", "")))
        return {
            "node_count": len(nodes),
            "edge_count": len(cache_edges),
            "nodes": nodes[:limit],
            "edges": cache_edges[: max(limit * 4, limit)],
        }

    def _build_causal_unexplained_report(self, session: SessionState, limit: int) -> Dict[str, Any]:
        fresh_counts, cumulative_counts = self._session_candidate_evidence_counts(session)
        panel_results = self._motif_panel_results(session)
        round_aware_reports = self._session_round_aware_reports(session)
        official_records = session.evidence_snapshots.get("official_records", {})
        ranked = self.history_store.rank_unexplained_outcomes(self.candidate_registry, limit=max(limit * 3, 10))
        rows: Dict[str, Dict[str, Any]] = {}
        seed_labels = self._dedupe(
            [row.get("label") for row in ranked.get("winners", []) + ranked.get("losers", [])]
            + [candidate.label for candidate in session.candidate_frontier]
            + [str(label) for batch in session.generated_batches[-3:] for label in batch.get("candidate_labels", [])]
        )
        for label in seed_labels:
            if not label:
                continue
            spec = self.candidate_registry.get(label)
            if spec is None:
                continue
            history = self._history_candidate_summary(label)
            panel = panel_results.get(label, {})
            round_report = round_aware_reports.get(label, {})
            fresh = fresh_counts.get(label, {})
            cumulative = cumulative_counts.get(label, {})
            official = official_records.get(label, {})
            positives = (
                float(history.get("official_positive_count", 0))
                + float(history.get("round_portable_count", 0))
                + float(history.get("local_pass_count", 0))
            )
            negatives = (
                2.0 * float(history.get("official_negative_count", 0))
                + float(history.get("round_reject_count", 0))
                + float(history.get("local_reject_count", 0))
                + float(history.get("motif_panel_reject_count", 0))
            )
            explanation_support = (
                float(fresh.get("idea_library", 0))
                + float(fresh.get("round_aware", 0))
                + (1.0 if panel.get("decision") == "pass" else 0.0)
            )
            why_ranked: List[str] = []
            if positives > explanation_support:
                why_ranked.append("positive_history_outpaces_fresh_explanation")
            if negatives > 0.0 and explanation_support > 0.0:
                why_ranked.append("fresh_explanation_conflicts_with_negative_history")
            if round_report.get("verdict") == "reject_local" and fresh.get("idea_library", 0) > 0:
                why_ranked.append("local_fresh_positive_vs_round_reject")
            if official.get("median_profit_delta_vs_baseline") is not None and float(official.get("median_profit_delta_vs_baseline") or 0.0) < 0.0:
                why_ranked.append("official_negative_delta")
            if panel.get("decision") == "review":
                why_ranked.append("panel_not_conclusive")
            row = {
                "label": label,
                "kind": spec.kind,
                "product_family": spec.product_family,
                "clone_cluster_id": history.get("clone_cluster_id"),
                "semantic_fingerprint": history.get("semantic_fingerprint"),
                "parent_labels": history.get("parent_labels", []),
                "latest_promotion_decision": history.get("latest_promotion_decision"),
                "fresh_counts": fresh,
                "cumulative_counts": cumulative,
                "panel": panel,
                "round_aware": round_report,
                "official": {
                    "median_profit_delta_vs_baseline": official.get("median_profit_delta_vs_baseline"),
                    "q1_like_profit_delta_vs_baseline": official.get("q1_like_profit_delta_vs_baseline"),
                    "median_max_drawdown_delta_vs_baseline": official.get("median_max_drawdown_delta_vs_baseline"),
                },
                "why_ranked": why_ranked,
                "explanation_gap": round(positives - explanation_support if positives >= negatives else negatives + explanation_support, 3),
            }
            rows[label] = row
        winners = [
            row for row in rows.values() if "positive_history_outpaces_fresh_explanation" in row.get("why_ranked", [])
        ]
        losers = [
            row for row in rows.values() if "fresh_explanation_conflicts_with_negative_history" in row.get("why_ranked", [])
        ]
        winners.sort(key=lambda item: (float(item.get("explanation_gap") or 0.0), item["label"]), reverse=True)
        losers.sort(key=lambda item: (float(item.get("explanation_gap") or 0.0), item["label"]), reverse=True)
        return {
            "winners": winners[:limit],
            "losers": losers[:limit],
            "candidate_rows": [rows[label] for label in sorted(rows)],
            "generated_at": utc_now_iso(),
        }

    def _session_candidate_evidence_counts(
        self,
        session: SessionState,
    ) -> tuple[Dict[str, Dict[str, int]], Dict[str, Dict[str, int]]]:
        fresh: Dict[str, Dict[str, int]] = {}
        cumulative: Dict[str, Dict[str, int]] = {}
        metrics = session.evidence_snapshots.get("session_metrics", {})
        previous_validation = metrics.get("artifact_validation", {}) if isinstance(metrics, dict) else {}
        for experiment in session.experiments:
            run_metrics = self._artifact_metrics_from_experiment(
                experiment,
                previous_validation.get(experiment.experiment_id) if isinstance(previous_validation, dict) else None,
            )
            if run_metrics is None or not run_metrics.get("artifact_valid", False):
                continue
            labels = [str(label) for label in run_metrics.get("tested_labels", []) if label]
            bucket = str(run_metrics.get("artifact_type"))
            target = fresh if self._source_for_experiment(experiment) == "fresh_evaluation" else None
            for label in labels:
                cumulative.setdefault(label, {"idea_library": 0, "round_aware": 0})[bucket] += 1
                if target is not None:
                    target.setdefault(label, {"idea_library": 0, "round_aware": 0})[bucket] += 1
        return fresh, cumulative

    def _session_round_aware_reports(self, session: SessionState) -> Dict[str, Dict[str, Any]]:
        snapshot = session.evidence_snapshots.get("round_aware", {})
        freshness = self._refresh_snapshot_artifacts(session, "round_aware") if isinstance(snapshot, dict) and snapshot else {}
        if freshness.get("status") in {"missing", "stale"}:
            return {}
        artifact_paths = snapshot.get("artifact_paths", {}) if isinstance(snapshot, dict) else {}
        raw_path = artifact_paths.get("round_aware_lane_approval")
        if not raw_path or not Path(str(raw_path)).exists():
            return {}
        artifact = normalize_round_aware_artifact(json.loads(Path(str(raw_path)).read_text()))
        reports: Dict[str, Dict[str, Any]] = {}
        for report in artifact.get("candidate_reports", []):
            label = str(report.get("label") or "")
            if not label:
                continue
            reports[label] = {
                "verdict": report.get("recommendation", {}).get("verdict"),
                "reasons": report.get("recommendation", {}).get("reasons", []),
                "round2_worst_total_pnl_delta": report.get("round_summaries", {}).get("ROUND_2", {}).get("worst_total_pnl_delta"),
            }
        return reports

    def dispatch(self, tool_name: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Route a public MCP/CLI tool name to the matching service method."""
        handlers = {
            "start_or_resume_session": self.start_or_resume_session,
            "continue_session": self.continue_session,
            "run_alpha_autoresearch_loop": self.run_alpha_autoresearch_loop,
            "get_session_status": self.get_session_status,
            "get_compact_session_status": self.get_compact_session_status,
            "cancel_session_operation": self.cancel_session_operation,
            "refresh_official_promotion_calibration": self.refresh_official_promotion_calibration,
            "get_top_candidates": self.get_top_candidates,
            "request_patch_plan": self.request_patch_plan,
            "export_session_report": self.export_session_report,
            "ingest_official_results": self.ingest_official_results,
            "record_official_batch": self.record_official_batch,
            "generate_official_rerun_bundle": self.generate_official_rerun_bundle,
            "report_promotion_hit_rates": self.report_promotion_hit_rates,
            "generate_candidate_batch": self.generate_candidate_batch,
            "attach_session_artifact": self.attach_session_artifact,
            "synthesize_candidate_variants": self.synthesize_candidate_variants,
            "generate_around_candidate": self.generate_around_candidate,
            "ablate_candidate": self.ablate_candidate,
            "quarantine_family": self.quarantine_family,
            "report_unexplained_outcomes": self.report_unexplained_outcomes,
            "report_cache_reuse": self.report_cache_reuse,
            "report_cache_observability": self.report_cache_observability,
            "preflight_eval_cache": self.preflight_eval_cache,
            "get_round3_context": self.get_round3_context,
            "score_round3_official_logs": self.score_round3_official_logs,
            "run_round3_replay_batch": self.run_round3_replay_batch,
            "run_round4_replay_batch": self.run_round4_replay_batch,
            "run_round5_replay_batch": self.run_round5_replay_batch,
            "run_algorithm_autoresearch_experiments": self.run_algorithm_autoresearch_experiments,
        }
        if tool_name not in handlers:
            raise ValueError(f"Unknown tool: {tool_name}")
        return handlers[tool_name](payload)

    def _round3_root(self, payload: Dict[str, Any]) -> Path:
        return Path(str(payload.get("round_root") or DEFAULT_ROUND3_ROOT)).resolve()

    def _round3_logs_root(self, payload: Dict[str, Any]) -> Path:
        return Path(str(payload.get("logs_root") or DEFAULT_ROUND3_OFFICIAL_LOGS_ROOT)).resolve()

    def _official_logs_root_for_session(
        self,
        session: SessionState,
        explicit_logs_root: Optional[Any] = None,
    ) -> Path:
        if explicit_logs_root:
            return Path(str(explicit_logs_root))
        constraint_root = session.constraints.get("official_logs_root")
        if constraint_root:
            return Path(str(constraint_root))
        round_name = self._dataset_scope_round(session)
        if round_name == "ROUND_3":
            return DEFAULT_ROUND3_OFFICIAL_LOGS_ROOT
        if round_name == "ROUND_4":
            return DEFAULT_ROUND4_OFFICIAL_LOGS_ROOT
        if round_name == "ROUND_5":
            return DEFAULT_ROUND5_OFFICIAL_LOGS_ROOT
        return DEFAULT_OFFICIAL_LOGS_ROOT

    def _round3_fill_prior_rate(self, priors: Dict[str, Any], product: str, relation: str) -> float:
        if relation.startswith("cross_or_marketable"):
            return 1.0
        product_relation = priors.get("by_product_relation", {})
        product_bucket = product_relation.get(product, {}).get(relation, {})
        if product_bucket.get("submitted_qty", 0):
            return float(product_bucket.get("fill_rate", 0.0))
        product_only = priors.get("by_product", {}).get(product, {})
        if product_only.get("submitted_qty", 0):
            return float(product_only.get("fill_rate", 0.0))
        relation_only = priors.get("by_relation", {}).get(relation, {})
        if relation_only.get("submitted_qty", 0):
            return float(relation_only.get("fill_rate", 0.0))
        if product in {"VEV_6000", "VEV_6500", "HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"}:
            return 0.0
        return 0.001

    def _official_fill_priors(self, round_name: str) -> Dict[str, Any]:
        root = ROOT / "tasks" / "generated"
        normalized_round = str(round_name).upper()
        prefix = "round5" if normalized_round == "ROUND_5" else ("round4" if normalized_round == "ROUND_4" else "round3")
        artifacts = sorted(root.glob(f"{prefix}_official_fill_audit_*_compact.json"))
        totals: Dict[str, Any] = {
            "artifact_count": 0,
            "round": str(round_name).upper(),
            "by_product": {},
            "by_product_side": {},
            "by_relation": {},
            "by_product_relation": {},
            "posterior_by_key": {},
        }

        def add_bucket(target: Dict[str, Any], key: str, source: Dict[str, Any]) -> None:
            bucket = target.setdefault(key, {"orders": 0, "submitted_qty": 0.0, "filled_qty": 0.0})
            bucket["orders"] += int(source.get("orders", 0) or 0)
            bucket["submitted_qty"] += float(source.get("submitted_qty", 0.0) or 0.0)
            bucket["filled_qty"] += float(source.get("filled_qty", 0.0) or 0.0)

        for path in artifacts:
            try:
                payload = json.loads(path.read_text())
            except Exception:
                continue
            summary = payload.get("summary", {})
            if not isinstance(summary, dict):
                continue
            totals["artifact_count"] += 1
            for product, bucket in summary.get("by_product", {}).items():
                if isinstance(bucket, dict):
                    add_bucket(totals["by_product"], str(product), bucket)
            for product, sides in summary.get("by_product_side", {}).items():
                product_target = totals["by_product_side"].setdefault(str(product), {})
                if isinstance(sides, dict):
                    for side, bucket in sides.items():
                        if isinstance(bucket, dict):
                            add_bucket(product_target, str(side), bucket)
            for relation, bucket in summary.get("by_relation", {}).items():
                if isinstance(bucket, dict):
                    add_bucket(totals["by_relation"], str(relation), bucket)
            for product, relations in summary.get("by_product_relation", {}).items():
                product_target = totals["by_product_relation"].setdefault(str(product), {})
                if isinstance(relations, dict):
                    for relation, bucket in relations.items():
                        if isinstance(bucket, dict):
                            add_bucket(product_target, str(relation), bucket)
            for row in summary.get("posterior_rows", []):
                if not isinstance(row, dict):
                    continue
                key = str(row.get("key") or "|".join(str(row.get(part) or "") for part in ("product", "side", "relation", "time_bucket")))
                add_bucket(totals["posterior_by_key"], key, row)

        def finalize(node: Dict[str, Any]) -> None:
            for value in node.values():
                if isinstance(value, dict) and "submitted_qty" in value:
                    submitted = float(value.get("submitted_qty", 0.0) or 0.0)
                    value["fill_rate"] = float(value.get("filled_qty", 0.0) or 0.0) / submitted if submitted else 0.0
                elif isinstance(value, dict):
                    finalize(value)

        finalize(totals["by_product"])
        finalize(totals["by_product_side"])
        finalize(totals["by_relation"])
        finalize(totals["by_product_relation"])
        finalize(totals["posterior_by_key"])
        if totals["artifact_count"] == 0:
            totals["fallback"] = "no_official_fill_audit_artifacts_found"
        return totals

    def _round3_official_fill_priors(self) -> Dict[str, Any]:
        return self._official_fill_priors("ROUND_3")

    def _round3_calibrated_fill_posterior(self, runs: List[Dict[str, Any]], round_name: str = "ROUND_3") -> Dict[str, Any]:
        by_name = {str(run.get("name")): run for run in runs}
        calibration_run_name = "q25" if "q25" in by_name else next((name for name in by_name if name.startswith("q")), next(iter(by_name), ""))
        run = by_name.get(calibration_run_name, {})
        aggregate = run.get("aggregate", {}) if isinstance(run, dict) else {}
        intent = aggregate.get("order_intent_summary", {}) if isinstance(aggregate, dict) else {}
        product_relations = intent.get("by_product_relation", {}) if isinstance(intent, dict) else {}
        priors = self._round3_official_fill_priors() if str(round_name).upper() == "ROUND_3" else self._official_fill_priors(round_name)
        by_product: Dict[str, Dict[str, Any]] = {}
        by_relation: Dict[str, Dict[str, Any]] = {}
        expected_filled_qty = 0.0
        submitted_qty = 0.0
        unsupported_products: Dict[str, Dict[str, Any]] = {}

        for product, relation_map in product_relations.items():
            if not isinstance(relation_map, dict):
                continue
            for relation, bucket in relation_map.items():
                if not isinstance(bucket, dict):
                    continue
                submitted = float(bucket.get("submitted_qty", 0.0) or 0.0)
                if submitted <= 0.0:
                    continue
                rate = self._round3_fill_prior_rate(priors, str(product), str(relation))
                expected = submitted * rate
                submitted_qty += submitted
                expected_filled_qty += expected
                product_bucket = by_product.setdefault(
                    str(product),
                    {"submitted_qty": 0.0, "expected_filled_qty": 0.0, "max_fill_rate": 0.0, "relations": {}},
                )
                product_bucket["submitted_qty"] += submitted
                product_bucket["expected_filled_qty"] += expected
                product_bucket["max_fill_rate"] = max(float(product_bucket.get("max_fill_rate", 0.0)), rate)
                product_bucket["relations"][str(relation)] = {
                    "submitted_qty": submitted,
                    "official_fill_rate": rate,
                    "expected_filled_qty": expected,
                }
                relation_bucket = by_relation.setdefault(str(relation), {"submitted_qty": 0.0, "expected_filled_qty": 0.0})
                relation_bucket["submitted_qty"] += submitted
                relation_bucket["expected_filled_qty"] += expected
                if rate <= 0.0:
                    unsupported = unsupported_products.setdefault(
                        str(product),
                        {"submitted_qty": 0.0, "replay_fill_qty": 0.0, "positive_replay_pnl": 0.0, "relations": []},
                    )
                    unsupported["submitted_qty"] += submitted
                    unsupported["relations"].append(str(relation))

        fill_qty = aggregate.get("fill_qty", {}) if isinstance(aggregate, dict) else {}
        product_pnl = aggregate.get("product_pnl", {}) if isinstance(aggregate, dict) else {}
        for product, unsupported in unsupported_products.items():
            unsupported["relations"] = sorted(set(unsupported.get("relations", [])))
            unsupported["replay_fill_qty"] = float(fill_qty.get(product, 0.0) or 0.0) if isinstance(fill_qty, dict) else 0.0
            pnl = float(product_pnl.get(product, 0.0) or 0.0) if isinstance(product_pnl, dict) else 0.0
            unsupported["positive_replay_pnl"] = max(0.0, pnl)

        replay_filled_qty = sum(float(value or 0.0) for value in fill_qty.values()) if isinstance(fill_qty, dict) else 0.0
        fill_scale = expected_filled_qty / replay_filled_qty if replay_filled_qty > 0.0 else 0.0
        q10 = by_name.get("q10", {}).get("aggregate", {}) if isinstance(by_name.get("q10", {}), dict) else {}
        no_fill_floor_pnl = float(q10.get("final_total_pnl", 0.0) or 0.0)
        upside_pnl = float(aggregate.get("final_total_pnl", 0.0) or 0.0) if isinstance(aggregate, dict) else 0.0
        calibrated_expected_pnl = min(upside_pnl, upside_pnl * min(1.0, fill_scale)) if upside_pnl > 0.0 else upside_pnl

        tail_products = {"VEV_6000", "VEV_6500"}
        alt_products = {"HYDROGEL_PACK", "VELVETFRUIT_EXTRACT"}
        unsupported_tail = {
            product: data
            for product, data in unsupported_products.items()
            if product in tail_products and (float(data.get("replay_fill_qty", 0.0)) > 0.0 or float(data.get("positive_replay_pnl", 0.0)) > 0.0)
        }
        unsupported_alt = {
            product: data
            for product, data in unsupported_products.items()
            if product in alt_products and (float(data.get("replay_fill_qty", 0.0)) > 0.0 or float(data.get("positive_replay_pnl", 0.0)) > 0.0)
        }
        checks = {
            "official_expected_fill_nonzero": expected_filled_qty >= 1.0 or (submitted_qty <= 0.0 and replay_filled_qty <= 0.0),
            "calibrated_or_q10_nonnegative": calibrated_expected_pnl >= 0.0 or no_fill_floor_pnl >= 0.0,
            "unsupported_tail_not_required": not unsupported_tail,
            "unsupported_alt_probe_only": True,
        }
        probe_reasons = []
        if unsupported_tail:
            probe_reasons.append("tail replay fills have zero official fill prior; do not count tail PnL until official tail fill odds become nonzero")
        if unsupported_alt:
            probe_reasons.append("HYDROGEL/VELVET replay fills are official-probe only because audit has zero fills")
        if fill_scale < 0.10 and replay_filled_qty > 0.0:
            probe_reasons.append("q-share replay fill count is much larger than official-calibrated expected fills")

        return {
            "calibration_run": calibration_run_name,
            "round": str(round_name).upper(),
            "official_fill_prior_artifact_count": priors.get("artifact_count", 0),
            "submitted_qty": submitted_qty,
            "replay_filled_qty": replay_filled_qty,
            "expected_filled_qty": expected_filled_qty,
            "fill_scale_vs_qshare": fill_scale,
            "qshare_upside_pnl": upside_pnl,
            "no_fill_floor_pnl": no_fill_floor_pnl,
            "calibrated_expected_pnl": calibrated_expected_pnl,
            "by_product": by_product,
            "by_relation": by_relation,
            "unsupported_products": unsupported_products,
            "unsupported_tail": unsupported_tail,
            "unsupported_alt": unsupported_alt,
            "checks": checks,
            "pass": all(checks.values()),
            "probe_reasons": probe_reasons,
            "official_probe_guidance": [
                "Use tiny more-marketable deep-voucher probes before blanket taker logic.",
                "Count HYDROGEL/VELVET as fill-probe sleeves until official fills appear.",
                "Keep tails out of promotion credit while official tail fill prior is zero.",
                "Treat q25/q50 PnL as upside scenario, not rejection/promotion truth.",
            ],
        }

    def _round4_calibrated_fill_posterior(self, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._round3_calibrated_fill_posterior(runs, round_name="ROUND_4")

    def _round3_replay_gate(
        self,
        runs: List[Dict[str, Any]],
        *,
        trader_data_internal_safety_threshold: Optional[int] = None,
    ) -> Dict[str, Any]:
        trader_data_threshold = int(
            trader_data_internal_safety_threshold
            if trader_data_internal_safety_threshold is not None
            else self._trader_data_internal_safety_threshold()
        )
        by_name = {str(run.get("name")): run.get("aggregate", {}) for run in runs}
        q10 = by_name.get("q10", {})
        day2 = by_name.get("day2_q25", {})
        disabled_products = ("VEV_5000", "VEV_5100", "VEV_5500")
        max_trader_data_len = max(
            (int(run.get("aggregate", {}).get("max_trader_data_len", 0) or 0) for run in runs),
            default=0,
        )
        max_positions = {}
        for aggregate in by_name.values():
            for product, value in aggregate.get("max_abs_position", {}).items():
                max_positions[product] = max(int(max_positions.get(product, 0)), int(value))
        hard_safety_checks = {
            "limit_violations_zero": all(float(run.get("aggregate", {}).get("limit_violations", 0.0)) == 0.0 for run in runs),
            "trader_data_len_ok": max_trader_data_len < trader_data_threshold,
            "disabled_products_flat": all(int(max_positions.get(product, 0)) == 0 for product in disabled_products),
        }
        if q10:
            hard_safety_checks["q10_nonnegative"] = float(q10.get("final_total_pnl", 0.0)) >= 0.0
            hard_safety_checks["q10_drawdown_ok"] = float(q10.get("max_day_drawdown", 0.0)) <= 80.0
        if day2:
            hard_safety_checks["day2_drawdown_ok"] = float(day2.get("max_day_drawdown", 0.0)) <= 70.0
            day2_product_holdout = self._algorithm_experiment_product_holdout_gate(
                [
                    {
                        "round": "ROUND_3",
                        "split": "holdout",
                        "product_pnl": day2.get("product_pnl", {}),
                        "product_max_drawdown": day2.get("product_max_drawdown", {}),
                        "max_abs_position": day2.get("max_abs_position", {}),
                    }
                ]
            )
            hard_safety_checks["day2_product_holdout_ok"] = bool(day2_product_holdout.get("pass"))
        else:
            day2_product_holdout = {"gate_kind": "per_round_product_holdout_v1", "pass": False, "holdout_run_count": 0}
        calibrated = self._round3_calibrated_fill_posterior(runs)
        checks = {
            **{f"hard_safety_{name}": value for name, value in hard_safety_checks.items()},
            **{f"calibrated_{name}": value for name, value in calibrated.get("checks", {}).items()},
        }
        risk_adjusted = {
            name: {
                "sharpe_proxy": float(aggregate.get("sharpe_proxy", 0.0)),
                "sortino_proxy": float(aggregate.get("sortino_proxy", 0.0)),
                "pnl_to_drawdown": float(aggregate.get("final_total_pnl", 0.0)) / max(1.0, float(aggregate.get("max_day_drawdown", 0.0))),
            }
            for name, aggregate in by_name.items()
        }
        return {
            "checks": checks,
            "hard_safety_pass": all(hard_safety_checks.values()),
            "calibrated_pass": bool(calibrated.get("pass")),
            "pass": all(hard_safety_checks.values()) and bool(calibrated.get("pass")),
            **self._trader_data_gate_metadata(trader_data_threshold),
            "max_trader_data_len": max_trader_data_len,
            "max_abs_position": max_positions,
            "per_round_product_holdout": day2_product_holdout,
            "risk_adjusted": risk_adjusted,
            "calibrated_fill_posterior": calibrated,
            "qshare_upside_scenarios": {
                name: {
                    "final_total_pnl": float(aggregate.get("final_total_pnl", 0.0)),
                    "max_day_drawdown": float(aggregate.get("max_day_drawdown", 0.0)),
                    "fill_qty": aggregate.get("fill_qty", {}),
                    "note": "scenario_only_not_promotion_gate",
                }
                for name, aggregate in by_name.items()
                if name.startswith("q") and name != "q10"
            },
        }

    def _round3_replay_summary(self, runs: List[Dict[str, Any]], gate: Dict[str, Any]) -> str:
        parts = []
        for run in runs:
            aggregate = run.get("aggregate", {})
            parts.append(
                f"{run.get('name')}: pnl={float(aggregate.get('final_total_pnl', 0.0)):.1f}, "
                f"dd={float(aggregate.get('max_day_drawdown', 0.0)):.1f}, "
                f"sh={float(aggregate.get('sharpe_proxy', 0.0)):.4f}, "
                f"so={float(aggregate.get('sortino_proxy', 0.0)):.4f}"
            )
        if gate.get("pass"):
            verdict = "PASS"
        elif gate.get("hard_safety_pass"):
            verdict = "SAFETY_PASS_CALIBRATED_FAIL"
        else:
            verdict = "FAIL"
        return f"Round 3 replay batch {verdict}; " + "; ".join(parts)

    def _validate_required(self, tool_name: str, payload: Dict[str, Any]) -> None:
        required = PUBLIC_TOOL_SCHEMAS[tool_name]["input_schema"].get("required", [])
        missing = [field for field in required if field not in payload]
        if missing:
            raise ValueError(f"Missing required fields for {tool_name}: {', '.join(missing)}")

    def _build_idea_library_command(
        self,
        session: SessionState,
        output_path: Path,
        candidate_labels: Optional[List[str]] = None,
    ) -> List[str]:
        prices_root = self._idea_library_prices_root(session)
        command = [
            sys.executable,
            str(SCRIPTS / "run_idea_library.py"),
            "--baseline",
            str(DEFAULT_BASELINE),
            "--prices-root",
            str(prices_root),
            "--focus-product",
            session.products[0] if session.products else DEFAULT_FOCUS_PRODUCT,
            "--output",
            str(output_path),
        ]
        for day in self._dataset_scope_discovery_days(session):
            command.extend(["--days", day])
        if candidate_labels:
            command.append("--candidate-labels")
            command.extend(candidate_labels)
        if session.constraints.get("max_runtime_ms"):
            seconds = max(30.0, float(session.constraints["max_runtime_ms"]) / 1000.0)
            per_candidate = max(20.0, seconds / max(session.max_candidates_per_batch, 1))
            command.extend(
                [
                    "--total-budget-seconds",
                    str(seconds),
                    "--per-candidate-budget-seconds",
                    str(per_candidate),
                ]
            )
        return command

    def _build_round_aware_command(self, session: SessionState, output_path: Path, candidate_labels: List[str]) -> List[str]:
        seeds = self._round_aware_seeds(session)
        total_budget = self._round_aware_budget_seconds(session)
        command = [
            sys.executable,
            str(SCRIPTS / "run_round_aware_lane_approval.py"),
            "--baseline",
            str(DEFAULT_BASELINE),
            "--seeds",
            str(seeds),
            "--total-budget-seconds",
            str(total_budget),
            "--output",
            str(output_path),
        ]
        for day in self._dataset_scope_holdout_days(session):
            command.extend(["--days", day])
        if candidate_labels:
            command.append("--candidate-labels")
            command.extend(candidate_labels)
        return command

    def _build_official_batch_command(self, output_path: Path, run_ids: List[str], logs_root: Path) -> List[str]:
        return [
            sys.executable,
            str(SCRIPTS / "score_official_batch.py"),
            "--logs-root",
            str(logs_root),
            "--ids",
            *run_ids,
            "--output",
            str(output_path),
        ]

    def _build_official_fill_audit_command(
        self,
        output_path: Path,
        log_path: Path,
        sidecar_path: Path,
        *,
        round_name: str,
    ) -> List[str]:
        round_number = int(str(round_name).replace("ROUND_", "") or 0)
        market_trade_lag = 1 if round_number == 4 else 0
        return [
            sys.executable,
            str(SCRIPTS / "round3_official_fill_audit.py"),
            "--log",
            str(log_path),
            "--sidecar",
            str(sidecar_path),
            "--round",
            str(round_number),
            "--market-trade-lag",
            str(market_trade_lag),
            "--compact",
            "--output",
            str(output_path),
        ]

    def _aggregate_official_fill_audits(self, audits: List[Dict[str, Any]]) -> Dict[str, Any]:
        totals: Dict[str, Any] = {
            "posterior_kind": "official_fill_posterior_v1",
            "audit_count": len(audits),
            "submitted_qty": 0.0,
            "filled_qty": 0.0,
            "by_product": {},
            "posterior_by_key": {},
            "unmatched_official_fill_count": 0,
        }

        def add_bucket(target: Dict[str, Any], key: str, source: Dict[str, Any]) -> None:
            bucket = target.setdefault(key, {"orders": 0, "submitted_qty": 0.0, "filled_qty": 0.0})
            bucket["orders"] += int(source.get("orders", 0) or 0)
            bucket["submitted_qty"] += float(source.get("submitted_qty", 0.0) or 0.0)
            bucket["filled_qty"] += float(source.get("filled_qty", source.get("official_filled_qty", 0.0)) or 0.0)

        for audit in audits:
            summary = audit.get("summary", {}) if isinstance(audit.get("summary"), dict) else {}
            totals["submitted_qty"] += float(summary.get("submitted_qty", 0.0) or 0.0)
            totals["filled_qty"] += float(summary.get("official_filled_qty", summary.get("filled_qty", 0.0)) or 0.0)
            totals["unmatched_official_fill_count"] += len(summary.get("unmatched_official_fills", []) or [])
            for product, bucket in summary.get("by_product", {}).items():
                if isinstance(bucket, dict):
                    add_bucket(totals["by_product"], str(product), bucket)
            for row in summary.get("posterior_rows", []):
                if isinstance(row, dict):
                    add_bucket(totals["posterior_by_key"], str(row.get("key") or ""), row)

        for section in ("by_product", "posterior_by_key"):
            for bucket in totals[section].values():
                submitted = float(bucket.get("submitted_qty", 0.0) or 0.0)
                bucket["fill_rate"] = float(bucket.get("filled_qty", 0.0) or 0.0) / submitted if submitted else 0.0
        totals["fill_rate"] = totals["filled_qty"] / totals["submitted_qty"] if totals["submitted_qty"] else 0.0
        return totals

    def _run_official_fill_audits(
        self,
        session: SessionState,
        *,
        candidate_label: str,
        run_ids: List[str],
        logs_root: Path,
        artifact_dir: Path,
        safe_label: str,
    ) -> Dict[str, Any]:
        round_name = self._dataset_scope_round(session)
        if round_name not in {"ROUND_3", "ROUND_4"}:
            return {}
        audits: List[Dict[str, Any]] = []
        artifact_paths: Dict[str, str] = {}
        for run_id in run_ids:
            log_path = logs_root / f"{run_id}.log"
            if not log_path.exists():
                log_path = logs_root / f"{run_id}.json"
            sidecar_path = logs_root / f"{run_id}.py"
            if not log_path.exists() or not sidecar_path.exists():
                continue
            output_path = artifact_dir / f"{'round4' if round_name == 'ROUND_4' else 'round3'}_official_fill_audit_{safe_label}_{run_id}_compact.json"
            command = self._build_official_fill_audit_command(output_path, log_path, sidecar_path, round_name=round_name)
            self._run_command(command, timeout_seconds=max(120.0, self._command_timeout(session) / 4.0))
            artifact_paths[f"official_fill_audit_{run_id}"] = str(output_path)
            audits.append(json.loads(output_path.read_text()))
        if not audits:
            return {}
        aggregate = self._aggregate_official_fill_audits(audits)
        aggregate_path = artifact_dir / f"official_fill_posterior_{safe_label}.json"
        payload = {
            "candidate_label": candidate_label,
            "round": round_name,
            "logs_root": str(logs_root),
            "run_ids": run_ids,
            "aggregate": aggregate,
            "audits": audits,
        }
        aggregate_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        artifact_paths["official_fill_posterior"] = str(aggregate_path)
        return {"summary": aggregate, "artifact_paths": artifact_paths}

    def _artifact_cache_dir(self) -> Path:
        return self.store.cache_dir()

    def _candidate_preflight_result_for_spec(
        self,
        spec: CandidateSpec,
        *,
        require_official_upload_safe: bool = False,
    ) -> Dict[str, Any]:
        try:
            result = preflight_candidate_path(
                Path(spec.path),
                skip_incompatible_legacy=True,
                require_official_upload_safe=require_official_upload_safe,
            )
        except Exception as exc:
            result = {
                "path": spec.path,
                "sha256": sha256_file(Path(spec.path)) if Path(spec.path).exists() else None,
                "status": "fail",
                "failures": [{"stage": "preflight", "message": f"{type(exc).__name__}: {exc}"}],
            }
        result = dict(result)
        result["label"] = spec.label
        result["kind"] = spec.kind
        result["product_family"] = spec.product_family
        return result

    def _candidate_preflight_block_for_spec(self, spec: CandidateSpec) -> Optional[Dict[str, Any]]:
        result = self._candidate_preflight_result_for_spec(spec)
        if result.get("status") == "pass":
            return None
        return {
            "label": spec.label,
            "path": result.get("path", spec.path),
            "sha256": result.get("sha256"),
            "status": result.get("status", "fail"),
            "kind": spec.kind,
            "product_family": spec.product_family,
            "block_reason": result.get("skip_reason") or "candidate_preflight_failed",
            "compatibility": result.get("compatibility", {}),
            "failures": result.get("failures", []),
        }

    def _candidate_official_upload_block_for_spec(self, spec: CandidateSpec) -> Optional[Dict[str, Any]]:
        result = self._candidate_preflight_result_for_spec(spec, require_official_upload_safe=True)
        if result.get("status") == "pass":
            return None
        return {
            "label": spec.label,
            "path": result.get("path", spec.path),
            "sha256": result.get("sha256"),
            "status": result.get("status", "fail"),
            "kind": spec.kind,
            "product_family": spec.product_family,
            "block_reason": result.get("skip_reason") or "official_upload_preflight_failed",
            "official_upload_safe": result.get("official_upload_safe"),
            "official_upload_safety_failures": result.get("official_upload_safety_failures", []),
            "compatibility": result.get("compatibility", {}),
            "failures": result.get("failures", []),
        }

    def _candidate_preflight_missing_registry_block(self, label: str) -> Dict[str, Any]:
        return {
            "label": label,
            "path": None,
            "sha256": None,
            "status": "fail",
            "block_reason": "candidate_registry_missing",
            "failures": [{"stage": "registry", "message": "candidate label is not in registry"}],
        }

    def _candidate_preflight_filter_labels(
        self,
        session: SessionState,
        candidate_labels: List[str],
        *,
        source_context: str,
    ) -> Dict[str, Any]:
        labels = self._dedupe([str(label) for label in candidate_labels if label])
        eligible: List[str] = []
        blocked: List[Dict[str, Any]] = []
        for label in labels:
            spec = self.candidate_registry.get(label)
            if spec is None:
                blocked.append(self._candidate_preflight_missing_registry_block(label))
                continue
            block = self._candidate_preflight_block_for_spec(spec)
            if block is not None:
                blocked.append(block)
                continue
            eligible.append(label)
        snapshot = {
            "session_id": session.session_id,
            "source_context": source_context,
            "input_candidate_labels": labels,
            "candidate_count": len(labels),
            "eligible_candidate_labels": eligible,
            "eligible_candidate_count": len(eligible),
            "blocked_candidate_labels": [str(item.get("label")) for item in blocked if item.get("label")],
            "blocked_candidate_count": len(blocked),
            "blocked_candidates": blocked,
            "status": "pass" if not blocked else "blocked",
            "generated_at": utc_now_iso(),
        }
        session.evidence_snapshots["candidate_preflight"] = snapshot
        return snapshot

    def _apply_candidate_preflight_to_generated_batch(
        self,
        session: SessionState,
        batch_index: int,
        *,
        source_context: str,
    ) -> Dict[str, Any]:
        if not 0 <= batch_index < len(session.generated_batches):
            return {}
        batch = session.generated_batches[batch_index]
        labels = self._dedupe([str(label) for label in batch.get("candidate_labels", []) if label])
        snapshot = self._candidate_preflight_filter_labels(session, labels, source_context=source_context)
        eligible = list(snapshot.get("eligible_candidate_labels", []))
        blocked_labels = set(str(label) for label in snapshot.get("blocked_candidate_labels", []) if label)
        existing_eligible = [str(label) for label in batch.get("eligible_candidate_labels", []) if label]
        if existing_eligible:
            eligible = [label for label in existing_eligible if label in set(eligible)]
        batch["eligible_candidate_labels"] = eligible
        batch["preflight_passed_candidate_labels"] = eligible
        batch["preflight_blocked_candidate_labels"] = sorted(blocked_labels)
        batch["preflight_blocked_candidates"] = list(snapshot.get("blocked_candidates", []))
        batch["candidate_preflight"] = {
            "candidate_count": snapshot.get("candidate_count", 0),
            "pass_count": snapshot.get("eligible_candidate_count", 0),
            "fail_count": snapshot.get("blocked_candidate_count", 0),
            "status": snapshot.get("status"),
            "source_context": source_context,
            "blocked_candidate_labels": sorted(blocked_labels),
            "generated_at": snapshot.get("generated_at"),
        }
        block_by_label = {
            str(item.get("label")): item
            for item in snapshot.get("blocked_candidates", [])
            if isinstance(item, dict) and item.get("label")
        }
        for proposal in batch.get("proposals", []):
            if not isinstance(proposal, dict):
                continue
            label = str(proposal.get("label") or "")
            if label in block_by_label:
                proposal["candidate_preflight"] = block_by_label[label]
                proposal["preflight_pass"] = False
            elif label in eligible:
                proposal["candidate_preflight"] = {"status": "pass"}
                proposal["preflight_pass"] = True
        return batch["candidate_preflight"]

    def _candidate_eval_signature(self, label: str) -> Dict[str, Any]:
        spec = self.candidate_registry.get(label)
        history = self._history_candidate_summary(label)
        if spec is None:
            fallback = history.get("candidate_fingerprint") or sha256_text(stable_json({"label": label, "source": "history_missing"}))
            return {"label": label, "candidate_fingerprint": fallback, "identity_source": "history_or_label"}
        path = Path(spec.path)
        metadata = candidate_metadata_for_path(path) if path.exists() else {}
        path_sha = sha256_file(path) if path.exists() else None
        fallback_fingerprint = history.get("candidate_fingerprint") or sha256_text(
            stable_json(
                {
                    "label": label,
                    "kind": spec.kind,
                    "product_family": spec.product_family,
                    "path": str(path),
                    "path_sha256": path_sha,
                }
            )
        )
        return {
            "label": label,
            "kind": spec.kind,
            "product_family": spec.product_family,
            "candidate_fingerprint": fallback_fingerprint,
            "semantic_fingerprint": metadata.get("semantic_fingerprint") or history.get("semantic_fingerprint"),
            "clone_cluster_id": metadata.get("clone_cluster_id") or history.get("clone_cluster_id"),
            "path_sha256": path_sha,
            "identity_source": "history" if history.get("candidate_fingerprint") else "registry_path_hash",
        }

    def _candidate_eval_signatures(self, candidate_labels: List[str]) -> List[Dict[str, Any]]:
        unique_labels = sorted(self._dedupe([str(label) for label in candidate_labels if label]))
        return [self._candidate_eval_signature(label) for label in unique_labels]

    def _candidate_set_cache_metadata(self, candidate_labels: List[str]) -> Dict[str, Any]:
        candidate_signatures = self._candidate_eval_signatures(candidate_labels)
        selected_candidates = [str(item.get("label")) for item in candidate_signatures if item.get("label")]
        return {
            "selected_candidates": selected_candidates,
            "selected_candidate_count": len(selected_candidates),
            "candidate_signatures": candidate_signatures,
            "selected_candidate_fingerprint": sha256_text(
                stable_json({"candidate_signatures": candidate_signatures})
            ),
        }

    def _cache_key(
        self,
        artifact_type: str,
        session: SessionState,
        execution_fingerprint: str,
        selected_candidate_fingerprint: str,
    ) -> str:
        return sha256_text(
            stable_json(
                {
                    "artifact_type": artifact_type,
                    "dataset_hash": self.store.compute_dataset_hash(session.dataset_scope),
                    "execution_fingerprint": execution_fingerprint,
                    "selected_candidate_fingerprint": selected_candidate_fingerprint,
                }
            )
        )

    def _idea_library_cache_descriptor(self, session: SessionState, candidate_labels: List[str]) -> Dict[str, Any]:
        runtime_ms = session.constraints.get("max_runtime_ms")
        total_budget_seconds = None
        per_candidate_budget_seconds = None
        if runtime_ms:
            total_budget_seconds = max(30.0, float(runtime_ms) / 1000.0)
            per_candidate_budget_seconds = max(20.0, total_budget_seconds / max(session.max_candidates_per_batch, 1))
        candidate_set = self._candidate_set_cache_metadata(candidate_labels)
        parameters = {
            "candidate_signatures": candidate_set["candidate_signatures"],
            "prices_root": str(self._idea_library_prices_root(session)),
            "focus_product": session.products[0] if session.products else DEFAULT_FOCUS_PRODUCT,
            "days": self._dataset_scope_discovery_days(session),
            "total_budget_seconds": total_budget_seconds,
            "per_candidate_budget_seconds": per_candidate_budget_seconds,
        }
        fingerprint = self.store.compute_experiment_fingerprint(
            SCRIPTS / "run_idea_library.py",
            parameters,
            session.dataset_scope,
        )
        return {
            **candidate_set,
            "artifact_type": "idea_library",
            "parameters": parameters,
            "fingerprint": fingerprint,
            "cache_key": self._cache_key(
                "idea_library",
                session,
                fingerprint,
                str(candidate_set["selected_candidate_fingerprint"]),
            ),
        }

    def _round_aware_cache_descriptor(self, session: SessionState, candidate_labels: List[str]) -> Dict[str, Any]:
        candidate_set = self._candidate_set_cache_metadata(candidate_labels)
        parameters = {
            "candidate_signatures": candidate_set["candidate_signatures"],
            "days": self._dataset_scope_holdout_days(session),
            "selected_round": "cross_round_holdout",
            "round_aware_seeds": self._round_aware_seeds(session),
            "total_budget_seconds": self._round_aware_budget_seconds(session),
        }
        fingerprint = self.store.compute_experiment_fingerprint(
            SCRIPTS / "run_round_aware_lane_approval.py",
            parameters,
            session.dataset_scope,
        )
        return {
            **candidate_set,
            "artifact_type": "round_aware",
            "parameters": parameters,
            "fingerprint": fingerprint,
            "cache_key": self._cache_key(
                "round_aware",
                session,
                fingerprint,
                str(candidate_set["selected_candidate_fingerprint"]),
            ),
        }

    def _artifact_cache_paths(self, artifact_type: str, cache_key: str) -> Dict[str, Path]:
        cache_dir = self._artifact_cache_dir()
        stem = f"{artifact_type}_{cache_key}"
        return {
            "artifact": cache_dir / f"{stem}.json",
            "metadata": cache_dir / f"{stem}.meta.json",
        }

    def _cache_preflight_check(
        self,
        session: SessionState,
        artifact_type: str,
        descriptor: Dict[str, Any],
    ) -> Dict[str, Any]:
        cache_key = str(descriptor.get("cache_key") or "")
        paths = self._artifact_cache_paths(artifact_type, cache_key)
        policy = self._cache_policy(session)
        artifact_path = paths["artifact"]
        metadata_path = paths["metadata"]
        reason = None
        metadata: Dict[str, Any] = {}
        validation: Dict[str, Any] = {
            "validation_state": "missing",
            "exists": artifact_path.exists(),
            "baseline_present": False,
        }
        if not policy.get("read_enabled", True):
            reason = "cache_read_disabled"
        elif not artifact_path.exists() or not metadata_path.exists():
            reason = "cache_entry_missing"
        else:
            try:
                metadata = json.loads(metadata_path.read_text())
            except (json.JSONDecodeError, OSError):
                metadata = {}
                reason = "metadata_unreadable"
            if reason is None:
                baseline = metadata.get("validation_baseline", {})
                if isinstance(baseline, dict) and "artifact" in baseline and isinstance(baseline.get("artifact"), dict):
                    baseline = baseline["artifact"]
                validation = self._artifact_validation(artifact_path, baseline)
                validation_state = str(validation.get("validation_state") or "baseline_missing")
                if validation_state != "valid":
                    reason = f"cache_validation_{validation_state}"
                else:
                    try:
                        artifact_payload = json.loads(artifact_path.read_text())
                    except (json.JSONDecodeError, OSError):
                        artifact_payload = {}
                        reason = "cache_artifact_unreadable"
                    if reason is None:
                        reason = self._cache_reuse_block_reason(
                            artifact_type,
                            metadata,
                            artifact_payload,
                            requested_descriptor=descriptor,
                        )
                if reason is None:
                    last_used_at = self._parse_cache_timestamp(
                        metadata.get("last_used_at") or metadata.get("last_hit_at") or metadata.get("created_at")
                    )
                    if last_used_at is not None and (
                        datetime.now(timezone.utc) - last_used_at > timedelta(days=int(policy["max_age_days"]))
                    ):
                        reason = "cache_entry_expired"
        would_hit = reason is None
        return {
            "artifact_type": artifact_type,
            "cache_key": cache_key,
            "would_hit": would_hit,
            "would_miss": not would_hit,
            "miss_reason": reason,
            "artifact_path": str(artifact_path),
            "metadata_path": str(metadata_path),
            "validation_state": validation.get("validation_state"),
            "selected_candidate_count": int(descriptor.get("selected_candidate_count", 0)),
            "selected_candidates": list(descriptor.get("selected_candidates", [])),
            "selected_candidate_fingerprint": descriptor.get("selected_candidate_fingerprint"),
            "execution_fingerprint": descriptor.get("fingerprint"),
            "producer_session_id": metadata.get("producer_session_id"),
            "hit_count": int(metadata.get("hit_count", 0)) if isinstance(metadata, dict) else 0,
            "last_used_at": metadata.get("last_used_at") if isinstance(metadata, dict) else None,
        }

    def _cache_policy(self, session: Optional[SessionState] = None) -> Dict[str, Any]:
        policy: Dict[str, Any] = {
            "read_enabled": True,
            "write_enabled": True,
            "prune_on_write": True,
            "max_age_days": DEFAULT_ARTIFACT_CACHE_MAX_AGE_DAYS,
            "max_entries": DEFAULT_ARTIFACT_CACHE_MAX_ENTRIES,
            "max_size_bytes": DEFAULT_ARTIFACT_CACHE_MAX_SIZE_BYTES,
        }
        constraints = session.constraints if session is not None else {}
        aliases = {
            "max_age_days": "max_age_days",
            "max_entries": "max_entries",
            "max_size_bytes": "max_size_bytes",
            "artifact_cache_max_age_days": "max_age_days",
            "artifact_cache_max_entries": "max_entries",
            "artifact_cache_max_size_bytes": "max_size_bytes",
            "read_enabled": "read_enabled",
            "write_enabled": "write_enabled",
            "prune_on_write": "prune_on_write",
        }

        def apply_policy(raw_policy: Any) -> None:
            if not isinstance(raw_policy, dict):
                return
            for source_key, target_key in aliases.items():
                value = raw_policy.get(source_key)
                if value is not None:
                    policy[target_key] = (
                        bool(value) if target_key in {"read_enabled", "write_enabled", "prune_on_write"} else int(value)
                    )

        apply_policy(constraints.get("cache_policy"))
        apply_policy(constraints.get("artifact_cache_policy"))
        for constraint_key, policy_key in (
            ("artifact_cache_max_age_days", "max_age_days"),
            ("artifact_cache_max_entries", "max_entries"),
            ("artifact_cache_max_size_bytes", "max_size_bytes"),
        ):
            if constraints.get(constraint_key) is not None:
                policy[policy_key] = int(constraints[constraint_key])
        policy["max_age_days"] = max(1, int(policy["max_age_days"]))
        policy["max_entries"] = max(1, int(policy["max_entries"]))
        policy["max_size_bytes"] = max(1, int(policy["max_size_bytes"]))
        policy["read_enabled"] = bool(policy["read_enabled"])
        policy["write_enabled"] = bool(policy["write_enabled"])
        policy["prune_on_write"] = bool(policy["prune_on_write"])
        return policy

    def _parse_cache_timestamp(self, value: Any) -> Optional[datetime]:
        if not value:
            return None
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _artifact_cache_entries(self) -> List[Dict[str, Any]]:
        cache_dir = self._artifact_cache_dir()
        entries: List[Dict[str, Any]] = []
        seen_metadata: set[Path] = set()
        seen_artifacts: set[Path] = set()
        for metadata_path in sorted(cache_dir.glob("*.meta.json")):
            seen_metadata.add(metadata_path)
            try:
                metadata = json.loads(metadata_path.read_text())
            except (json.JSONDecodeError, OSError):
                metadata = {}
            artifact_type = str(metadata.get("artifact_type") or metadata_path.name.split("_", 1)[0] or "unknown")
            cache_key = str(metadata.get("cache_key") or metadata_path.name.replace(".meta.json", "").split("_", 1)[-1])
            paths = self._artifact_cache_paths(artifact_type, cache_key)
            artifact_path = paths["artifact"]
            seen_artifacts.add(artifact_path)
            validation = self._artifact_validation(
                artifact_path,
                metadata.get("validation_baseline") if isinstance(metadata, dict) else None,
            )
            entry = {
                "artifact_type": artifact_type,
                "cache_key": cache_key,
                "artifact_path": artifact_path,
                "metadata_path": metadata_path,
                "artifact_exists": artifact_path.exists(),
                "metadata_exists": metadata_path.exists(),
                "validation": validation,
                "metadata": metadata if isinstance(metadata, dict) else {},
                "last_used_at": (
                    metadata.get("last_used_at")
                    or metadata.get("last_hit_at")
                    or metadata.get("created_at")
                    or self._path_timestamp_iso(artifact_path)
                ),
                "size_bytes": sum(
                    int(path.stat().st_size)
                    for path in (artifact_path, metadata_path)
                    if path.exists()
                ),
            }
            entries.append(entry)
        for artifact_path in sorted(cache_dir.glob("*.json")):
            if artifact_path.name.endswith(".meta.json") or artifact_path in seen_artifacts:
                continue
            entries.append(
                {
                    "artifact_type": artifact_path.stem.split("_", 1)[0],
                    "cache_key": artifact_path.stem.split("_", 1)[-1],
                    "artifact_path": artifact_path,
                    "metadata_path": artifact_path.with_suffix(".meta.json"),
                    "artifact_exists": True,
                    "metadata_exists": False,
                    "validation": self._artifact_validation(artifact_path),
                    "metadata": {},
                    "last_used_at": self._path_timestamp_iso(artifact_path),
                    "size_bytes": int(artifact_path.stat().st_size),
                }
            )
        return entries

    def _path_timestamp_iso(self, path: Path) -> Optional[str]:
        if not path.exists():
            return None
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).replace(microsecond=0).isoformat()

    def _remove_cache_entry(self, entry: Dict[str, Any], reason: str) -> Dict[str, Any]:
        cache_dir = self._artifact_cache_dir().resolve()
        removed_paths: List[str] = []
        for key in ("artifact_path", "metadata_path"):
            raw_path = entry.get(key)
            if not isinstance(raw_path, Path):
                continue
            try:
                resolved = raw_path.resolve()
            except OSError:
                continue
            try:
                resolved.relative_to(cache_dir)
            except ValueError:
                continue
            if resolved.exists():
                resolved.unlink()
                removed_paths.append(str(resolved))
        return {
            "artifact_type": entry.get("artifact_type"),
            "cache_key": entry.get("cache_key"),
            "reason": reason,
            "removed_paths": removed_paths,
        }

    def _prune_artifact_cache(self, session: Optional[SessionState] = None) -> Dict[str, Any]:
        policy = self._cache_policy(session)
        now = datetime.now(timezone.utc)
        entries = self._artifact_cache_entries()
        removed: List[Dict[str, Any]] = []
        survivors: List[Dict[str, Any]] = []
        for entry in entries:
            validation = entry.get("validation", {})
            metadata_exists = bool(entry.get("metadata_exists"))
            artifact_exists = bool(entry.get("artifact_exists"))
            if not metadata_exists or not artifact_exists:
                removed.append(self._remove_cache_entry(entry, "orphaned"))
                continue
            validation_state = str(validation.get("validation_state") or "baseline_missing")
            if validation_state in {"changed", "missing"}:
                removed.append(self._remove_cache_entry(entry, f"invalid_{validation_state}"))
                continue
            last_used_at = self._parse_cache_timestamp(entry.get("last_used_at"))
            if last_used_at is not None and now - last_used_at > timedelta(days=int(policy["max_age_days"])):
                removed.append(self._remove_cache_entry(entry, "expired"))
                continue
            survivors.append(entry)
        survivors.sort(
            key=lambda item: (
                self._parse_cache_timestamp(item.get("last_used_at")) or datetime.fromtimestamp(0, tz=timezone.utc),
                str(item.get("cache_key") or ""),
            )
        )
        total_size = sum(int(entry.get("size_bytes", 0)) for entry in survivors)
        while len(survivors) > int(policy["max_entries"]):
            removed.append(self._remove_cache_entry(survivors.pop(0), "entry_cap"))
        while survivors and total_size > int(policy["max_size_bytes"]):
            entry = survivors.pop(0)
            total_size -= int(entry.get("size_bytes", 0))
            removed.append(self._remove_cache_entry(entry, "size_cap"))
        return {
            "policy": policy,
            "removed_count": len(removed),
            "removed": removed,
            "remaining_count": len(survivors),
        }

    def _update_cache_metadata(
        self,
        artifact_type: str,
        cache_key: str,
        updater: Any,
    ) -> Optional[Dict[str, Any]]:
        paths = self._artifact_cache_paths(artifact_type, cache_key)
        metadata_path = paths["metadata"]
        if not metadata_path.exists():
            return None
        try:
            metadata = json.loads(metadata_path.read_text())
        except (json.JSONDecodeError, OSError):
            metadata = {}
        updated = updater(dict(metadata))
        if not isinstance(updated, dict):
            return metadata if isinstance(metadata, dict) else {}
        self.store.write_json_atomic(metadata_path, updated)
        return updated

    def _record_cache_consumption(
        self,
        artifact_type: str,
        cache_key: str,
        *,
        consumer_session_id: str,
        source_context: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        timestamp = utc_now_iso()

        def updater(metadata: Dict[str, Any]) -> Dict[str, Any]:
            consumers = metadata.get("consumer_sessions", {})
            if not isinstance(consumers, dict):
                consumers = {}
            consumer = consumers.get(consumer_session_id, {})
            if not isinstance(consumer, dict):
                consumer = {}
            consumer["session_id"] = consumer_session_id
            consumer["hit_count"] = int(consumer.get("hit_count", 0)) + 1
            consumer["last_used_at"] = timestamp
            if source_context:
                consumer["last_source_context"] = str(source_context)
            consumers[consumer_session_id] = consumer
            metadata["consumer_sessions"] = consumers
            metadata["consumer_session_ids"] = sorted(consumers)
            metadata["consumer_session_count"] = len(consumers)
            metadata["hit_count"] = int(metadata.get("hit_count", 0)) + 1
            metadata["last_used_at"] = timestamp
            metadata["last_hit_at"] = timestamp
            return metadata

        return self._update_cache_metadata(artifact_type, cache_key, updater)

    def _cache_reuse_block_reason(
        self,
        artifact_type: str,
        metadata: Dict[str, Any],
        artifact: Dict[str, Any],
        *,
        requested_descriptor: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        descriptor = requested_descriptor or {}
        requested_parameters = descriptor.get("parameters", {}) if isinstance(descriptor.get("parameters"), dict) else {}
        artifact_metadata = artifact.get("metadata", {}) if isinstance(artifact.get("metadata"), dict) else {}
        requested_total = self._optional_float(requested_parameters.get("total_budget_seconds"))
        produced_total = max(
            self._optional_float(metadata.get("total_budget_seconds")) or 0.0,
            self._optional_float(artifact_metadata.get("total_budget_seconds")) or 0.0,
        )
        if requested_total is not None and produced_total > 0.0 and produced_total + 1e-9 < requested_total:
            return "cache_budget_too_small"

        def truthy_partial(value: Any) -> bool:
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return float(value) > 0.0
            if isinstance(value, str):
                return value.lower() in {"partial", "timed_out", "timeout", "budget_exhausted", "max_total_runtime_seconds"}
            if isinstance(value, list):
                return bool(value)
            return False

        partial_keys = (
            "aborted_for_budget",
            "aborted_candidates",
            "timed_out",
            "timeout",
            "stopped_for_budget_guard",
            "partial",
            "stopped_reason",
        )
        for source in (metadata, artifact_metadata, artifact):
            if not isinstance(source, dict):
                continue
            for key in partial_keys:
                if truthy_partial(source.get(key)):
                    return "cache_partial_or_timed_out"
        for row in list(artifact.get("ranked_candidates", [])) + list(artifact.get("candidate_reports", [])):
            if isinstance(row, dict) and truthy_partial(row.get("aborted_for_budget")):
                return "cache_partial_or_timed_out"
        selected = artifact_metadata.get("selected_candidates") or metadata.get("selected_candidates")
        if artifact_type == "round_aware" and isinstance(selected, list):
            report_labels = {
                str(report.get("label"))
                for report in artifact.get("candidate_reports", [])
                if isinstance(report, dict) and report.get("label")
            }
            if report_labels and len(report_labels) < len({str(label) for label in selected if label}):
                return "cache_partial_or_timed_out"
        return None

    def _load_cached_eval_artifact(
        self,
        artifact_type: str,
        cache_key: str,
        *,
        policy_session: Optional[SessionState] = None,
        consumer_session_id: Optional[str] = None,
        source_context: Optional[str] = None,
        requested_descriptor: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        paths = self._artifact_cache_paths(artifact_type, cache_key)
        if not self._cache_policy(policy_session).get("read_enabled", True):
            return None
        artifact_path = paths["artifact"]
        metadata_path = paths["metadata"]
        if not artifact_path.exists() or not metadata_path.exists():
            return None
        metadata = json.loads(metadata_path.read_text())
        baseline = metadata.get("validation_baseline", {})
        if isinstance(baseline, dict) and "artifact" in baseline and isinstance(baseline.get("artifact"), dict):
            baseline = baseline["artifact"]
        validation = self._artifact_validation(artifact_path, baseline)
        last_used_at = self._parse_cache_timestamp(
            metadata.get("last_used_at") or metadata.get("last_hit_at") or metadata.get("created_at")
        )
        if last_used_at is not None and (
            datetime.now(timezone.utc) - last_used_at > timedelta(days=int(self._cache_policy(policy_session)["max_age_days"]))
        ):
            self._remove_cache_entry(
                {
                    "artifact_type": artifact_type,
                    "cache_key": cache_key,
                    "artifact_path": artifact_path,
                    "metadata_path": metadata_path,
                },
                "expired_on_read",
            )
            return None
        if validation.get("validation_state") != "valid":
            self._remove_cache_entry(
                {
                    "artifact_type": artifact_type,
                    "cache_key": cache_key,
                    "artifact_path": artifact_path,
                    "metadata_path": metadata_path,
                },
                f"invalid_on_read_{validation.get('validation_state') or 'unknown'}",
            )
            return None
        artifact = json.loads(artifact_path.read_text())
        if self._cache_reuse_block_reason(
            artifact_type,
            metadata,
            artifact,
            requested_descriptor=requested_descriptor,
        ):
            return None
        if consumer_session_id:
            metadata = self._record_cache_consumption(
                artifact_type,
                cache_key,
                consumer_session_id=consumer_session_id,
                source_context=source_context,
            ) or metadata
        return {
            "artifact": artifact,
            "cache_artifact_path": artifact_path,
            "cache_metadata_path": metadata_path,
            "metadata": {**metadata, "validation": validation},
        }

    def _store_cached_eval_artifact(
        self,
        artifact_type: str,
        cache_key: str,
        artifact: Dict[str, Any],
        *,
        source_path: Path,
        cache_metadata: Dict[str, Any],
        policy_session: Optional[SessionState] = None,
    ) -> Dict[str, Any]:
        paths = self._artifact_cache_paths(artifact_type, cache_key)
        artifact_path = paths["artifact"]
        metadata_path = paths["metadata"]
        policy = self._cache_policy(policy_session)
        if not policy.get("write_enabled", True):
            metadata = {
                **cache_metadata,
                "artifact_type": artifact_type,
                "cache_key": cache_key,
                "status": "write_disabled",
                "cache_hit": False,
                "created_at": utc_now_iso(),
                "source_path": str(source_path),
                "cache_policy": policy,
            }
            return {
                "artifact_path": source_path,
                "metadata_path": metadata_path,
                "metadata": metadata,
            }
        self.store.write_json_atomic(artifact_path, artifact)
        baseline = self._artifact_validation_baseline(artifact_path)
        metadata = {
            **cache_metadata,
            "artifact_type": artifact_type,
            "cache_key": cache_key,
            "created_at": utc_now_iso(),
            "last_used_at": utc_now_iso(),
            "hit_count": int(cache_metadata.get("hit_count", 0)),
            "source_path": str(source_path),
            "cache_artifact_path": str(artifact_path),
            "validation_baseline": baseline,
        }
        self.store.write_json_atomic(metadata_path, metadata)
        if policy.get("prune_on_write", True):
            self._prune_artifact_cache(session=policy_session)
        return {
            "artifact_path": artifact_path,
            "metadata_path": metadata_path,
            "metadata": metadata,
        }

    def _validation_baseline_for_paths(self, artifact_paths: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        baseline: Dict[str, Dict[str, Any]] = {}
        for name, raw_path in artifact_paths.items():
            baseline[name] = self._artifact_validation_baseline(Path(str(raw_path)))
        return baseline

    def _new_experiment_record(
        self,
        session: SessionState,
        *,
        experiment_kind: str,
        fingerprint: str,
        command: List[str],
        script_path: str,
        artifact_paths: Dict[str, str],
        summary: str,
        validation_baseline: Optional[Dict[str, Dict[str, Any]]] = None,
        cache_metadata: Optional[Dict[str, Any]] = None,
    ) -> ExperimentRecord:
        return ExperimentRecord(
            experiment_id=f"exp_{len(session.experiments) + 1:03d}",
            experiment_kind=experiment_kind,
            fingerprint=fingerprint,
            dataset_hash=self.store.compute_dataset_hash(session.dataset_scope),
            command=command,
            script_path=script_path,
            dataset_scope=session.dataset_scope,
            artifact_paths=artifact_paths,
            summary=summary,
            created_at=session.updated_at,
            validation_baseline=validation_baseline or self._validation_baseline_for_paths(artifact_paths),
            cache_metadata=dict(cache_metadata or {"status": "none"}),
        )

    def _official_candidate_identity(
        self,
        candidate_label: str,
        candidate_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        spec = self.candidate_registry.get(candidate_label)
        raw_path = candidate_path or (spec.path if spec is not None else "")
        path = Path(raw_path) if raw_path else None
        code_hash = sha256_file(path) if path is not None and path.exists() and path.is_file() else None
        canonical_source_hash = self._canonical_python_source_hash(path) if path is not None else None
        identity = {
            "candidate_label": candidate_label,
            "candidate_path": str(path) if path is not None else None,
            "candidate_code_hash": code_hash,
            "candidate_canonical_source_hash": canonical_source_hash,
            "canonical_source_policy": "python_source_newline_v1" if canonical_source_hash else None,
        }
        identity["candidate_identity_hash"] = sha256_text(stable_json(identity))
        return identity

    def _canonical_python_source_hash(self, path_value: Any) -> Optional[str]:
        if not path_value:
            return None
        path = Path(str(path_value))
        if not path.exists() or not path.is_file():
            return None
        try:
            source = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError):
            return None
        # Official sidecars can be rewritten with different line endings or a
        # different final-newline convention. Normalize only those text-level
        # serialization details; real code text differences must still fail.
        return sha256_text("\n".join(source.splitlines()))

    def _official_artifact_canonical_source_match(
        self,
        observed_identity: Dict[str, Any],
        identity_guard: Dict[str, Any],
    ) -> Dict[str, Any]:
        expected_path = identity_guard.get("current_candidate_path") or identity_guard.get("candidate_path")
        observed_path = observed_identity.get("candidate_path") or observed_identity.get("sidecar_code_path")
        if not expected_path or not observed_path:
            expected_hash = (
                identity_guard.get("expected_candidate_canonical_source_hash")
                or identity_guard.get("current_candidate_canonical_source_hash")
            )
            observed_hash = observed_identity.get("sidecar_canonical_source_sha256")
            if not expected_hash or not observed_hash:
                return {
                    "matched": False,
                    "reason": "missing_candidate_or_sidecar_path",
                    "expected_path": expected_path,
                    "observed_path": observed_path,
                }
        else:
            expected_hash = (
                identity_guard.get("expected_candidate_canonical_source_hash")
                or identity_guard.get("current_candidate_canonical_source_hash")
                or self._canonical_python_source_hash(expected_path)
            )
            observed_hash = observed_identity.get("sidecar_canonical_source_sha256") or self._canonical_python_source_hash(observed_path)
        if not expected_hash or not observed_hash:
            return {
                "matched": False,
                "reason": "canonical_source_unavailable",
                "expected_path": expected_path,
                "observed_path": observed_path,
            }
        return {
            "matched": expected_hash == observed_hash,
            "match_kind": "canonical_python_source",
            "expected_path": str(expected_path),
            "observed_path": str(observed_path),
            "expected_canonical_source_hash": expected_hash,
            "observed_canonical_source_hash": observed_hash,
        }

    def _official_bundle_candidate_identity(
        self,
        session: SessionState,
        candidate_label: str,
    ) -> Dict[str, Any]:
        bundle = session.evidence_snapshots.get("official_rerun_bundle", {})
        if not isinstance(bundle, dict):
            return {}
        for item in bundle.get("candidates", []):
            if isinstance(item, dict) and item.get("candidate_label") == candidate_label:
                return {
                    "official_bundle_hash": bundle.get("official_bundle_hash") or item.get("official_bundle_hash"),
                    "expected_candidate_code_hash": item.get("candidate_code_hash"),
                    "expected_candidate_canonical_source_hash": item.get("candidate_canonical_source_hash"),
                    "expected_candidate_identity_hash": item.get("candidate_identity_hash"),
                    "candidate_path": item.get("candidate_path"),
                }
        return {}

    def _validate_official_ingest_identity(
        self,
        session: SessionState,
        candidate_label: str,
        payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        bundle_identity = self._official_bundle_candidate_identity(session, candidate_label)
        expected_code_hash = (
            payload.get("expected_candidate_code_hash")
            or payload.get("candidate_code_hash")
            or bundle_identity.get("expected_candidate_code_hash")
        )
        expected_identity_hash = (
            payload.get("expected_candidate_identity_hash")
            or payload.get("candidate_identity_hash")
            or bundle_identity.get("expected_candidate_identity_hash")
        )
        expected_canonical_source_hash = (
            payload.get("expected_candidate_canonical_source_hash")
            or payload.get("candidate_canonical_source_hash")
            or bundle_identity.get("expected_candidate_canonical_source_hash")
        )
        expected_bundle_hash = payload.get("official_bundle_hash") or bundle_identity.get("official_bundle_hash")
        if expected_bundle_hash and bundle_identity.get("official_bundle_hash") and expected_bundle_hash != bundle_identity.get("official_bundle_hash"):
            raise ValueError(
                f"Official bundle hash mismatch for {candidate_label}: "
                f"{expected_bundle_hash} != {bundle_identity.get('official_bundle_hash')}"
            )
        current = self._official_candidate_identity(candidate_label, bundle_identity.get("candidate_path"))
        if not expected_code_hash and current.get("candidate_code_hash"):
            expected_code_hash = current.get("candidate_code_hash")
        if not expected_canonical_source_hash and current.get("candidate_canonical_source_hash"):
            expected_canonical_source_hash = current.get("candidate_canonical_source_hash")
        current_canonical_source_hash = current.get("candidate_canonical_source_hash")
        canonical_source_match = bool(
            expected_canonical_source_hash
            and current_canonical_source_hash
            and str(current_canonical_source_hash).lower() == str(expected_canonical_source_hash).lower()
        )
        raw_hash_mismatch_canonical_match = False
        if expected_code_hash and str(current.get("candidate_code_hash") or "").lower() != str(expected_code_hash).lower():
            if canonical_source_match:
                raw_hash_mismatch_canonical_match = True
            else:
                raise ValueError(
                    f"Candidate code hash mismatch for {candidate_label}: "
                    f"{current.get('candidate_code_hash')} != {expected_code_hash}"
                )
        identity_hash_mismatch_canonical_match = False
        if expected_identity_hash and str(current.get("candidate_identity_hash") or "").lower() != str(expected_identity_hash).lower():
            if canonical_source_match:
                identity_hash_mismatch_canonical_match = True
            else:
                raise ValueError(
                    f"Candidate identity hash mismatch for {candidate_label}: "
                    f"{current.get('candidate_identity_hash')} != {expected_identity_hash}"
                )
        if bundle_identity and not expected_code_hash:
            raise ValueError(f"Official bundle for {candidate_label} lacks candidate_code_hash; regenerate bundle before attaching run ids.")
        return {
            "guard_kind": "official_candidate_code_hash",
            "candidate_label": candidate_label,
            "official_bundle_hash": expected_bundle_hash,
            "expected_candidate_code_hash": expected_code_hash,
            "current_candidate_code_hash": current.get("candidate_code_hash"),
            "current_candidate_path": current.get("candidate_path"),
            "expected_candidate_canonical_source_hash": expected_canonical_source_hash,
            "current_candidate_canonical_source_hash": current_canonical_source_hash,
            "canonical_source_policy": current.get("canonical_source_policy"),
            "raw_hash_mismatch_canonical_match": raw_hash_mismatch_canonical_match,
            "expected_candidate_identity_hash": expected_identity_hash,
            "current_candidate_identity_hash": current.get("candidate_identity_hash"),
            "identity_hash_mismatch_canonical_match": identity_hash_mismatch_canonical_match,
            "checked": bool(expected_code_hash or expected_identity_hash or expected_bundle_hash),
        }

    def _validate_official_artifact_identity(
        self,
        candidate_label: str,
        candidate_artifact: Path,
        identity_guard: Dict[str, Any],
        *,
        allow_unverified: bool = False,
    ) -> Dict[str, Any]:
        try:
            artifact = normalize_official_batch_artifact(json.loads(candidate_artifact.read_text()))
        except (OSError, json.JSONDecodeError):
            return {"checked": False, "reason": "artifact_unreadable"}
        expected = identity_guard.get("expected_candidate_code_hash") or identity_guard.get("current_candidate_code_hash")
        observed: List[Dict[str, Any]] = []
        mismatches: List[Dict[str, Any]] = []
        canonical_matches: List[Dict[str, Any]] = []
        missing_identity_run_ids: List[Any] = []
        run_count = 0
        for run in artifact.get("runs", []):
            if not isinstance(run, dict):
                continue
            run_count += 1
            identity = run.get("candidate_identity", {})
            if not isinstance(identity, dict):
                missing_identity_run_ids.append(run.get("id"))
                continue
            code_hash = identity.get("candidate_code_hash")
            if not code_hash:
                missing_identity_run_ids.append(run.get("id"))
                continue
            item = {
                "run_id": run.get("id"),
                "candidate_code_hash": str(code_hash).lower(),
                "candidate_path": identity.get("candidate_path"),
                "sidecar_code_path": identity.get("sidecar_code_path"),
                "sidecar_normalized_final_newline_sha256": identity.get("sidecar_normalized_final_newline_sha256"),
                "sidecar_canonical_source_sha256": identity.get("sidecar_canonical_source_sha256"),
                "identity_source": identity.get("identity_source"),
            }
            observed.append(item)
            if expected and str(code_hash).lower() != str(expected).lower():
                reconciliation = self._official_artifact_canonical_source_match(item, identity_guard)
                item["hash_reconciliation"] = reconciliation
                if reconciliation.get("matched"):
                    canonical_matches.append(item)
                else:
                    mismatches.append(item)
        if mismatches:
            raise ValueError(
                f"Official artifact candidate hash mismatch for {candidate_label}: "
                f"expected {expected}, observed {mismatches[:3]}"
            )
        if expected and not observed and not allow_unverified:
            raise ValueError(
                f"Official artifact for {candidate_label} has no candidate_identity hashes; "
                "rerun official scoring with submitted code identity fields or pass "
                "allow_unverified_official_identity=true to attach as explicitly unverified."
            )
        if expected and missing_identity_run_ids and not allow_unverified:
            raise ValueError(
                f"Official artifact for {candidate_label} has partial candidate_identity coverage; "
                f"missing run ids: {missing_identity_run_ids[:10]}"
            )
        return {
            "checked": bool(observed),
            "fail_closed": bool(expected and not allow_unverified),
            "allow_unverified": bool(allow_unverified),
            "expected_candidate_code_hash": expected,
            "run_count": run_count,
            "missing_identity_run_count": len(missing_identity_run_ids),
            "missing_identity_run_ids": missing_identity_run_ids[:10],
            "observed_count": len(observed),
            "observed_identities": observed[:10],
            "canonical_source_match_count": len(canonical_matches),
            "canonical_source_matches": canonical_matches[:10],
        }

    def _record_official_batch_internal(
        self,
        session: SessionState,
        payload: Dict[str, Any],
    ) -> tuple[str, Dict[str, Any]]:
        candidate = self._resolve_candidate(session, payload.get("candidate_id"), payload.get("candidate_label"))
        candidate_label = candidate.label if candidate is not None else payload.get("candidate_label")
        if not candidate_label:
            raise ValueError("candidate_id or candidate_label required")
        identity_guard = self._validate_official_ingest_identity(session, str(candidate_label), payload)

        run_ids = sorted({str(item) for item in payload.get("run_ids", [])})
        if not run_ids:
            raise ValueError("run_ids required")
        baseline_run_ids = sorted(
            {
                str(item)
                for item in (payload.get("baseline_run_ids", []) or self._numeric_baseline_ids(session))
            }
        )
        logs_root = self._official_logs_root_for_session(session, payload.get("logs_root"))
        artifact_dir = self.store.artifact_dir(session.session_id)
        safe_label = candidate_label.replace(" ", "_")
        official_records = session.evidence_snapshots.setdefault("official_records", {})
        record_key = self._official_record_key(candidate_label, run_ids, baseline_run_ids, logs_root)
        existing_record = official_records.get(candidate_label)
        if isinstance(existing_record, dict) and existing_record.get("record_key") == record_key:
            if self._official_record_artifacts_exist(existing_record):
                if candidate is not None:
                    candidate.metadata["official"] = existing_record
                return candidate_label, dict(existing_record)

        candidate_artifact = artifact_dir / f"official_batch_{safe_label}.json"
        candidate_command = self._build_official_batch_command(candidate_artifact, run_ids, logs_root)
        self._run_command(candidate_command, timeout_seconds=max(120.0, self._command_timeout(session) / 4.0))
        official_artifact_identity = self._validate_official_artifact_identity(
            str(candidate_label),
            candidate_artifact,
            identity_guard,
            allow_unverified=bool(payload.get("allow_unverified_official_identity")),
        )
        candidate_summary = summarize_official_batch(
            normalize_official_batch_artifact(json.loads(candidate_artifact.read_text()))
        )

        baseline_summary: Optional[Dict[str, Any]] = None
        baseline_artifacts: Dict[str, str] = {}
        if baseline_run_ids:
            baseline_artifact = artifact_dir / f"official_batch_{safe_label}_baseline.json"
            baseline_command = self._build_official_batch_command(baseline_artifact, baseline_run_ids, logs_root)
            self._run_command(baseline_command, timeout_seconds=max(120.0, self._command_timeout(session) / 4.0))
            baseline_summary = summarize_official_batch(
                normalize_official_batch_artifact(json.loads(baseline_artifact.read_text()))
            )
            baseline_artifacts["official_batch_baseline"] = str(baseline_artifact)

        fill_audit = self._run_official_fill_audits(
            session,
            candidate_label=str(candidate_label),
            run_ids=run_ids,
            logs_root=logs_root,
            artifact_dir=artifact_dir,
            safe_label=safe_label,
        )
        fill_audit_artifacts = fill_audit.get("artifact_paths", {}) if isinstance(fill_audit.get("artifact_paths"), dict) else {}
        official_fill_posterior = fill_audit.get("summary") if isinstance(fill_audit.get("summary"), dict) else None

        record = {
            "candidate_label": candidate_label,
            "round": self._dataset_scope_round(session),
            "run_ids": run_ids,
            "baseline_run_ids": baseline_run_ids,
            "logs_root": str(logs_root),
            "record_key": record_key,
            "notes": payload.get("notes"),
            "identity_guard": identity_guard,
            "official_artifact_identity": official_artifact_identity,
            "artifact_paths": {"official_batch_score": str(candidate_artifact), **baseline_artifacts, **fill_audit_artifacts},
            **candidate_summary,
            "median_profit_delta_vs_baseline": self._summary_delta(candidate_summary, baseline_summary, "median_profit"),
            "q1_like_profit_delta_vs_baseline": self._summary_delta(candidate_summary, baseline_summary, "q1_like_profit"),
            "median_max_drawdown_delta_vs_baseline": self._summary_delta(
                candidate_summary,
                baseline_summary,
                "median_max_drawdown",
            ),
            "baseline_summary": baseline_summary,
        }
        if official_fill_posterior is not None:
            record["official_fill_posterior"] = official_fill_posterior
        official_records[candidate_label] = record
        if candidate is not None:
            candidate.metadata["official"] = record

        session.experiments.append(
            self._new_experiment_record(
                session,
                experiment_kind="official_batch_record",
                fingerprint=self.store.compute_experiment_fingerprint(
                    SCRIPTS / "score_official_batch.py",
                    {
                        "candidate_label": candidate_label,
                        "run_ids": run_ids,
                        "baseline_run_ids": baseline_run_ids,
                        "logs_root": str(logs_root),
                        "round": self._dataset_scope_round(session),
                    },
                    session.dataset_scope,
                ),
                command=candidate_command,
                script_path=str(SCRIPTS / "score_official_batch.py"),
                artifact_paths={"official_batch_score": str(candidate_artifact), **baseline_artifacts, **fill_audit_artifacts},
                summary=f"Recorded official batch for {candidate_label}.",
            )
        )
        return candidate_label, record

    def _ingest_official_result_records(
        self,
        session: SessionState,
        records: List[Dict[str, Any]],
    ) -> str:
        if not records:
            return ""
        labels: List[str] = []
        skipped = 0
        seen_keys: set[str] = set()
        for record in records:
            candidate_label = str(record.get("candidate_label") or record.get("candidate_id") or "")
            run_ids = sorted({str(item) for item in record.get("run_ids", [])})
            baseline_run_ids = sorted(
                {
                    str(item)
                    for item in (record.get("baseline_run_ids", []) or self._numeric_baseline_ids(session))
                }
            )
            key = self._official_record_key(
                candidate_label,
                run_ids,
                baseline_run_ids,
                self._official_logs_root_for_session(session, record.get("logs_root")),
            )
            if key in seen_keys:
                skipped += 1
                continue
            seen_keys.add(key)
            before = dict(session.evidence_snapshots.get("official_records", {}).get(candidate_label, {}))
            candidate_label, stored = self._record_official_batch_internal(session, record)
            if before and before.get("record_key") == stored.get("record_key"):
                skipped += 1
                continue
            labels.append(candidate_label)
        if labels and skipped:
            return f"Ingested official results for {', '.join(labels)}. Skipped {skipped} duplicate official retries."
        if labels:
            return f"Ingested official results for {', '.join(labels)}."
        return f"Skipped {skipped} duplicate official retries."

    def _command_timeout(self, session: SessionState) -> float:
        if session.constraints.get("max_runtime_ms"):
            return max(180.0, float(session.constraints["max_runtime_ms"]) / 1000.0 + 90.0)
        return 1800.0

    def _run_command(self, command: List[str], timeout_seconds: float) -> None:
        try:
            completed = subprocess.run(
                command,
                check=True,
                cwd=ROOT,
                timeout=timeout_seconds,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as exc:
            stdout = (exc.stdout or "").strip()
            stderr = (exc.stderr or "").strip()
            detail = {
                "command": command,
                "returncode": exc.returncode,
                "stdout": stdout,
                "stderr": stderr,
            }
            raise RuntimeError(json.dumps(detail, indent=2, sort_keys=True)) from exc
        except subprocess.TimeoutExpired as exc:
            detail = {
                "command": command,
                "timeout_seconds": timeout_seconds,
                "stdout": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "").strip() if isinstance(exc.stderr, str) else "",
            }
            raise TimeoutError(json.dumps(detail, indent=2, sort_keys=True)) from exc
        if completed.stdout or completed.stderr:
            return

    def _sync_history(self, session: SessionState) -> None:
        loaded_registry = load_candidate_registry()
        loaded_registry.update(self.candidate_registry)
        self.candidate_registry = loaded_registry
        self.history_store.ingest_session(session, self.candidate_registry)
        self._refresh_history_identities(reload_registry=False)

    def _refresh_history_identities(self, *, reload_registry: bool = True) -> Dict[str, Any]:
        if reload_registry:
            self.candidate_registry = load_candidate_registry()
        return self.history_store.refresh_candidate_identities(self.candidate_registry, source_filter="synthesized")

    def _backfill_history_from_existing_sessions(self) -> None:
        if self.history_store.path.exists():
            return
        for manifest_path in sorted(self.store.root.glob("*/manifest.json")):
            session_id = manifest_path.parent.name
            try:
                session = self.store.load(session_id)
            except Exception:
                continue
            self.history_store.ingest_session(session, self.candidate_registry)

    def _semantic_fingerprint_health(self) -> Dict[str, Any]:
        registry_missing: List[str] = []
        generated_count = 0
        for label, spec in self.candidate_registry.items():
            if spec.source != "synthesized":
                continue
            generated_count += 1
            metadata = candidate_metadata_for_path(Path(spec.path))
            if not metadata.get("semantic_fingerprint"):
                registry_missing.append(label)
        history = self.history_store.load()
        ledger_missing = [
            label
            for label, row in history.get("candidates", {}).items()
            if isinstance(row, dict)
            and row.get("source") == "synthesized"
            and not row.get("semantic_fingerprint")
        ]
        return {
            "generated_registry_count": generated_count,
            "generated_registry_missing_semantic_count": len(registry_missing),
            "generated_registry_missing_semantic_labels": registry_missing[:25],
            "generated_ledger_missing_semantic_count": len(ledger_missing),
            "generated_ledger_missing_semantic_labels": ledger_missing[:25],
            "enforced_on_registry_load": True,
        }

    def _guidance_requests_refresh(self, guidance: Optional[str]) -> bool:
        if not guidance:
            return False
        lowered = guidance.lower()
        refresh_words = ("refresh", "rerun", "force", "new eval", "re-evaluate")
        return any(word in lowered for word in refresh_words)

    def _resolve_refresh_mode(self, session: SessionState, payload: Dict[str, Any]) -> str:
        payload_mode = payload.get("refresh_mode")
        if payload_mode:
            return payload_mode
        if session.constraints.get("force_fresh_eval"):
            return "force_fresh"
        return "auto"

    def _extract_candidates(
        self,
        artifact: Dict[str, Any],
        limit: int,
        *,
        session: Optional[SessionState] = None,
    ) -> List[CandidateRecord]:
        ranked = artifact.get("ranked_candidates", [])
        candidates: List[CandidateRecord] = []
        shared_round_aware = self._shared_round_aware_history()
        for row in ranked:
            if len(candidates) >= limit:
                break
            row_family = self._infer_candidate_product_family(row.get("label"))
            if session is not None and not self._candidate_family_in_session_scope(
                session,
                label=str(row.get("label") or ""),
                kind=str(row.get("kind") or "candidate"),
                product_family=row_family,
            ):
                continue
            candidate_id = self._candidate_id(row)
            risks = list(row.get("suite_reasons", []))
            if row.get("worst_median_max_drawdown_delta", 0.0) > 0.0:
                risks.append("Raised median max drawdown on local proxy replay.")
            if row.get("min_q1_total_pnl_delta", 0.0) < 0.0:
                risks.append("Negative q1-like basket behavior in at least one trusted profile.")
            history_summary = self._history_candidate_summary(row.get("label"))
            if history_summary.get("official_negative_count", 0) > 0:
                risks.append("Historical official evidence negative for same candidate.")
            if history_summary.get("round_reject_count", 0) > 0:
                risks.append("Historical round-aware rejection seen for same candidate.")
            if history_summary.get("motif_panel_reject_count", 0) > 0:
                risks.append("Historical motif activation panel rejected same candidate.")
            shared_round_report = shared_round_aware.get(row.get("label"), {})
            trust_vetoes = self._trust_vetoes_for_row(row, history_summary, shared_round_report)
            evidence_summary = (
                f"Suite verdict {row.get('suite_verdict', 'unknown')}; "
                f"restore verdict {row.get('restore_verdict', 'unknown')}; "
                f"min median delta {row.get('min_median_total_pnl_delta')}; "
                f"min q1 delta {row.get('min_q1_total_pnl_delta')}."
            )
            if shared_round_report:
                evidence_summary = (
                    f"{evidence_summary} Shared round-aware {shared_round_report.get('verdict', 'unknown')}."
                )
            if history_summary:
                evidence_summary = (
                    f"{evidence_summary} History local+ {history_summary.get('local_pass_count', 0)}"
                    f" official+ {history_summary.get('official_positive_count', 0)}"
                    f" official- {history_summary.get('official_negative_count', 0)}."
                )
            history_official = self.history_store.official_record_for_candidate(str(row.get("label")))
            candidates.append(
                CandidateRecord(
                    candidate_id=candidate_id,
                    label=row["label"],
                    name=row["label"].replace("_", " "),
                    hypothesis=row.get("thesis", row["label"]),
                    candidate_path=row["path"],
                    kind=row.get("kind", "candidate"),
                    suite_verdict=row.get("suite_verdict", "unknown"),
                    restore_verdict=row.get("restore_verdict", "unknown"),
                    estimated_edge=self._optional_float(row.get("min_median_total_pnl_delta")),
                    diversification_score=self._diversification_score(row),
                    confidence=VERDICT_CONFIDENCE.get(row.get("suite_verdict", ""), 0.20),
                    main_risks=self._dedupe(risks),
                    evidence_summary=evidence_summary,
                    metadata={
                        "focus_product": row.get("focus_product"),
                        "pepper_clean": row.get("pepper_clean"),
                        "locality_pass": row.get("locality_pass"),
                        "restore_pass": row.get("restore_pass"),
                        "product_family": row_family,
                        "runtime_seconds": row.get("runtime_seconds"),
                        "score_tuple": row.get("score_tuple", []),
                        "history": history_summary,
                        "official": history_official,
                        "historical_official": history_official,
                        "shared_round_aware": shared_round_report,
                        "fresh_metrics": {
                            "min_median_total_pnl_delta": row.get("min_median_total_pnl_delta"),
                            "min_q1_total_pnl_delta": row.get("min_q1_total_pnl_delta"),
                            "worst_median_max_drawdown_delta": row.get("worst_median_max_drawdown_delta"),
                        },
                        "trust_vetoes": trust_vetoes,
                        "quarantine": self.history_store.quarantine_for_candidate(
                            str(row.get("label") or ""),
                            str(row.get("kind") or "candidate"),
                            row_family,
                        ),
                    },
                )
            )
        return candidates

    def _extract_rejected_candidates(self, artifact: Dict[str, Any]) -> List[Dict[str, Any]]:
        rejected: List[Dict[str, Any]] = []
        for row in artifact.get("ranked_candidates", []):
            if row.get("suite_verdict") in {"reject_local", "indistinguishable_local"}:
                rejected.append(
                    {
                        "label": row.get("label"),
                        "suite_verdict": row.get("suite_verdict"),
                        "reasons": row.get("suite_reasons", []),
                    }
                )
        return rejected

    def _trust_vetoes_for_row(
        self,
        row: Dict[str, Any],
        history_summary: Dict[str, Any],
        shared_round_report: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        vetoes: List[Dict[str, Any]] = []
        min_median = self._optional_float(row.get("min_median_total_pnl_delta"))
        min_q1 = self._optional_float(row.get("min_q1_total_pnl_delta"))
        drawdown = self._optional_float(row.get("worst_median_max_drawdown_delta"))
        if min_median is None or min_q1 is None:
            vetoes.append({"code": "fresh_margin_missing"})
        elif min_median < 0.0 or min_q1 < 0.0:
            vetoes.append({"code": "fresh_margin_fail", "min_median_total_pnl_delta": min_median, "min_q1_total_pnl_delta": min_q1})
        if drawdown is not None and drawdown > 0.0:
            vetoes.append({"code": "catastrophic_drawdown_lane", "worst_median_max_drawdown_delta": drawdown})
        if int(history_summary.get("official_negative_count", 0)) > 0 and int(history_summary.get("official_positive_count", 0)) == 0:
            vetoes.append({"code": "historical_official_negative"})
        if int(history_summary.get("round_reject_count", 0)) > 0:
            vetoes.append({"code": "historical_round_reject"})
        if shared_round_report.get("verdict") == "reject_local":
            vetoes.append({"code": "shared_round_reject"})
        return vetoes

    def _candidate_id(self, row: Dict[str, Any]) -> str:
        candidate_path = Path(row.get("path", ""))
        payload = {
            "label": row.get("label"),
            "path": row.get("path"),
            "candidate_sha256": self.store.compute_experiment_fingerprint(
                candidate_path,
                {"mode": "candidate_identity"},
                {},
            )
            if candidate_path.exists()
            else None,
            "suite_verdict": row.get("suite_verdict"),
            "restore_verdict": row.get("restore_verdict"),
            "score_tuple": row.get("score_tuple"),
        }
        return f"cand_{self.store.compute_dataset_hash(payload)[:16]}"

    def _diversification_score(self, row: Dict[str, Any]) -> Optional[float]:
        locality_pass = row.get("locality_pass")
        pepper_clean = row.get("pepper_clean")
        if locality_pass is None or pepper_clean is None:
            return None
        return float(int(bool(locality_pass)) + int(bool(pepper_clean))) / 2.0

    def _optional_float(self, value: Any) -> Optional[float]:
        if value is None:
            return None
        return float(value)

    def _dedupe(self, values: List[str]) -> List[str]:
        seen = set()
        ordered: List[str] = []
        for value in values:
            if value and value not in seen:
                seen.add(value)
                ordered.append(value)
        return ordered

    def _idea_library_tested_labels(self, artifact: Dict[str, Any]) -> List[str]:
        ranked_labels = [
            str(row.get("label"))
            for row in artifact.get("ranked_candidates", [])
            if row.get("label")
        ]
        aborted_labels = [str(label) for label in artifact.get("aborted_candidates", []) if label]
        tested_labels = self._dedupe(ranked_labels + aborted_labels)
        if tested_labels:
            return tested_labels
        selected = [
            str(label)
            for label in artifact.get("metadata", {}).get("selected_candidates", [])
            if label
        ]
        return self._dedupe(selected)

    def _round_aware_tested_labels(self, artifact: Dict[str, Any]) -> List[str]:
        report_labels = [
            str(report.get("label"))
            for report in artifact.get("candidate_reports", [])
            if report.get("label")
        ]
        aborted_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("aborted_candidates", [])
            if label
        ]
        tested_labels = self._dedupe(report_labels + aborted_labels)
        if tested_labels:
            return tested_labels
        selected = [
            str(label)
            for label in artifact.get("metadata", {}).get("selected_candidates", [])
            if label
        ]
        return self._dedupe(selected)

    def _count_named_artifact_path(self, session: SessionState, stem: str, tested_count: int) -> Path:
        artifact_dir = self.store.artifact_dir(session.session_id)
        return artifact_dir / f"{stem}_{tested_count}.json"

    def _persist_session_artifact(self, path: Path, payload: Dict[str, Any]) -> Path:
        serialized = json.dumps(payload, indent=2, sort_keys=True)
        target = path
        if target.exists():
            if target.read_text() == serialized:
                return target
            suffix = 2
            while True:
                candidate = target.with_name(f"{target.stem}_v{suffix}{target.suffix}")
                if not candidate.exists():
                    target = candidate
                    break
                if candidate.read_text() == serialized:
                    return candidate
                suffix += 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(serialized)
        return target

    def _persist_idea_library_artifact(self, session: SessionState, artifact: Dict[str, Any]) -> Path:
        tested_count = len(self._idea_library_tested_labels(artifact))
        path = self._count_named_artifact_path(session, "idea_library_summary", tested_count)
        return self._persist_session_artifact(path, artifact)

    def _round_aware_artifacts_mergeable(self, existing: Dict[str, Any], incoming: Dict[str, Any]) -> bool:
        existing_meta = existing.get("metadata", {})
        incoming_meta = incoming.get("metadata", {})
        scalar_keys = ("baseline", "mask_probability", "seeds", "queue_share")
        for key in scalar_keys:
            left = existing_meta.get(key)
            right = incoming_meta.get(key)
            if left is not None and right is not None and left != right:
                return False
        list_keys = ("selected_rounds", "selected_days")
        for key in list_keys:
            left = [str(item) for item in existing_meta.get(key, [])]
            right = [str(item) for item in incoming_meta.get(key, [])]
            if left and right and left != right:
                return False
        return True

    def _persist_round_aware_artifact(
        self,
        session: SessionState,
        incoming_artifact: Dict[str, Any],
        incoming_path: Optional[Path] = None,
        source: Optional[str] = None,
    ) -> tuple[Dict[str, Any], Path, bool]:
        artifact = normalize_round_aware_artifact(incoming_artifact)
        merged = False
        existing_snapshot = session.evidence_snapshots.get("round_aware", {})
        existing_source = str(existing_snapshot.get("source") or "").strip().lower()
        existing_path_raw = existing_snapshot.get("artifact_paths", {}).get("round_aware_lane_approval")
        should_try_merge = source not in {"shared", "shared_bootstrap"}
        if should_try_merge and existing_source not in {"", "shared", "shared_bootstrap"} and existing_path_raw:
            existing_path = Path(str(existing_path_raw))
            if incoming_path is None or existing_path.resolve() != incoming_path.resolve():
                if existing_path.exists():
                    existing_artifact = normalize_round_aware_artifact(json.loads(existing_path.read_text()))
                    if self._round_aware_artifacts_mergeable(existing_artifact, artifact):
                        source_paths = [str(existing_path.resolve())]
                        if incoming_path is not None:
                            source_paths.append(str(incoming_path.resolve()))
                        artifact = merge_round_aware_artifacts(
                            existing_artifact,
                            artifact,
                            source_artifacts=source_paths,
                        )
                        merged = True
        tested_count = len(self._round_aware_tested_labels(artifact))
        stem = "round_aware_lane_approval_merged" if merged else "round_aware_lane_approval"
        path = self._count_named_artifact_path(session, stem, tested_count)
        return artifact, self._persist_session_artifact(path, artifact), merged

    def _files_likely_affected(self, candidate: CandidateRecord) -> List[str]:
        files = ["algorithm.py"]
        candidate_path = Path(candidate.candidate_path)
        if candidate_path.exists():
            try:
                files.append(str(candidate_path.relative_to(ROOT)))
            except ValueError:
                files.append(str(candidate_path))
        files.extend(
            [
                "scripts/run_idea_library.py",
                "scripts/run_offline_approval.py",
                "scripts/run_diversified_offline_approval.py",
                "scripts/run_round_aware_lane_approval.py",
                "scripts/score_official_batch.py",
            ]
        )
        return self._dedupe(files)

    def _implementation_steps(self, candidate: CandidateRecord) -> List[str]:
        return [
            f"Inspect {candidate.candidate_path} against algorithm.py and isolate the behavior that drives {candidate.label}.",
            "Port only the targeted product-local logic into algorithm.py or a shared helper without broad rewrites.",
            "Re-run local compile and approval tooling, then compare against the current anchor before any official submission.",
        ]

    def _verification_steps(self, session: SessionState, candidate: CandidateRecord) -> List[str]:
        steps = [
            "python -m py_compile algorithm.py datamodel.py",
            "python scripts/run_offline_approval.py --challenger algorithm.py --label session_candidate",
            "python scripts/run_diversified_offline_approval.py --challenger algorithm.py --label session_candidate",
        ]
        round_aware_snapshot = self._evidence_snapshot_for_candidate(candidate, "round_aware")
        if round_aware_snapshot is not None:
            steps.append(
                f"python scripts/run_round_aware_lane_approval.py --candidate-labels {candidate.label} --output tasks/generated/sessions/{session.session_id}/artifacts/round_aware_recheck_{candidate.label}.json"
            )
        official_snapshot = candidate.metadata.get("official")
        if official_snapshot is not None:
            ids = official_snapshot.get("run_ids", [])
            if ids:
                steps.append(
                    f"python scripts/score_official_batch.py --ids {' '.join(ids)} --output tasks/generated/sessions/{session.session_id}/artifacts/official_batch_recheck.json"
                )
        steps.append(f"Confirm candidate-specific risks remain acceptable for {candidate.label}.")
        return steps

    def _candidate_patch_diff(self, candidate: CandidateRecord) -> Dict[str, Any]:
        base_path = ROOT / "algorithm.py"
        candidate_path = Path(candidate.candidate_path)
        if not base_path.exists() or not candidate_path.exists():
            return {
                "available": False,
                "reason": "base_or_candidate_missing",
                "base_path": str(base_path),
                "candidate_path": str(candidate_path),
            }
        base_source = self._strip_candidate_headers_from_source(base_path.read_text())
        candidate_source = self._strip_candidate_headers_from_source(candidate_path.read_text())
        diff_lines = list(
            difflib.unified_diff(
                base_source.splitlines(),
                candidate_source.splitlines(),
                fromfile="algorithm.py",
                tofile=str(candidate_path),
                lineterm="",
            )
        )
        return {
            "available": True,
            "base_path": str(base_path),
            "candidate_path": str(candidate_path),
            "diff_line_count": len(diff_lines),
            "unified_diff": "\n".join(diff_lines),
        }

    def _evidence_snapshot_for_candidate(self, candidate: CandidateRecord, evidence_key: str) -> Optional[Dict[str, Any]]:
        return candidate.metadata.get(evidence_key)

    def _render_markdown_report(self, session: SessionState) -> str:
        metrics = self._ensure_session_metrics(session)
        canonical_frontier = session.evidence_snapshots.get("canonical_frontier", {})
        unexplained = session.evidence_snapshots.get("unexplained_outcomes", {})
        fingerprint_health = session.evidence_snapshots.get("semantic_fingerprint_health") or self._semantic_fingerprint_health()
        promotion_dashboard = session.evidence_snapshots.get("promotion_hit_rate_dashboard") or self._promotion_hit_rate_dashboard(session, limit=5)
        promotion_dashboard_unique = session.evidence_snapshots.get(
            "promotion_hit_rate_dashboard_unique_label"
        ) or self._promotion_hit_rate_dashboard(session, limit=5, mode="unique_label")
        official_bundle = session.evidence_snapshots.get("official_rerun_bundle_preview") or self._official_rerun_bundle(
            session,
            limit=5,
            persist=False,
        )
        lines = [
            f"# Prosperity Research Session {session.session_id}",
            "",
            f"- Status: {session.status}",
            f"- Session role: {session.session_role}",
            f"- Objective: {session.objective}",
            f"- Products: {', '.join(session.products)}",
            f"- Dataset scope: {json.dumps(session.dataset_scope, sort_keys=True)}",
            f"- Experiments: {len(session.experiments)}",
            f"- Top candidates: {len(session.candidate_frontier)}",
            f"- Rejected ideas: {len(session.rejected_candidates)}",
            f"- Next action: {session.next_action}",
            f"- Latest eval source: {metrics.get('latest_eval_source', 'none')}",
            f"- Generated unique labels: {metrics.get('generated_unique_count', 0)}",
            (
                f"- Tested unique labels: {metrics.get('tested_unique_count', 0)} "
                f"({metrics.get('tested_unique_count_source', 'fresh_evaluation_only')})"
            ),
            f"- Selected/tested count: {metrics.get('evaluation_totals', {}).get('selected_tested_count', 0)}",
            f"- Completed report count: {metrics.get('evaluation_totals', {}).get('completed_report_count', 0)}",
            f"- Cumulative tested unique labels: {metrics.get('all_sources_tested_unique_count', 0)}",
            f"- Cumulative selected/tested count: {metrics.get('cumulative_evaluation_totals', {}).get('selected_tested_count', 0)}",
            f"- Cumulative completed report count: {metrics.get('cumulative_evaluation_totals', {}).get('completed_report_count', 0)}",
            f"- Claim ready: {metrics.get('claim_ready', False)}",
            f"- Stale evidence count: {metrics.get('stale_evidence_count', 0)}",
            f"- Duplicate evaluation fingerprints: {metrics.get('duplicate_evaluation_fingerprint_count', 0)}",
            f"- Cache hits: {metrics.get('cache_hit_count', 0)}",
            f"- Cache summary: {json.dumps(metrics.get('cache_summary', {}), sort_keys=True)}",
            f"- Validation summary: {json.dumps(metrics.get('validation_summary', {}), sort_keys=True)}",
            f"- Adaptive local-search summary: {json.dumps(metrics.get('adaptive_local_search_summary', {}), sort_keys=True)}",
            f"- Semantic fingerprint health: {json.dumps(fingerprint_health, sort_keys=True)}",
            f"- Canonical frontier: {', '.join(canonical_frontier.get('labels', [])) if isinstance(canonical_frontier, dict) else 'none'}",
            f"- Manual quarantined families: {len(session.constraints.get('manual_quarantined_families', []))}",
            "",
            "## Last Summary",
            "",
            session.last_summary or "None.",
            "",
            "## Evidence",
            "",
        ]
        lines.extend(
            [
                "## Official Rerun Bundle",
                "",
                f"- Pending wait_official candidates: {official_bundle.get('candidate_count', 0)}",
            ]
        )
        for item in official_bundle.get("candidates", [])[:5]:
            lines.append(f"- {item.get('candidate_label')}: rank {item.get('rank')} edge {item.get('estimated_edge')}")
        lines.extend(
            [
                "",
                "## Promotion Hit Rates",
                "",
                f"- Product family: {json.dumps(promotion_dashboard.get('product_family', []), sort_keys=True)}",
                f"- Motif / recipe: {json.dumps(promotion_dashboard.get('motif', []), sort_keys=True)}",
                f"- Unique-label product family: {json.dumps(promotion_dashboard_unique.get('product_family', []), sort_keys=True)}",
                f"- Next alpha campaigns: {json.dumps(self._next_alpha_campaigns(session).get('campaigns', []), sort_keys=True)}",
                "",
            ]
        )
        if not session.evidence_snapshots:
            lines.append("- None.")
        else:
            for key, snapshot in session.evidence_snapshots.items():
                lines.append(f"- {key}: {json.dumps(snapshot, sort_keys=True)}")
        if session.generated_batches:
            lines.extend(["", "## Generated Batches", ""])
            for batch in session.generated_batches[-3:]:
                lines.append(f"- batch {batch.get('batch_id')}: {json.dumps(batch, sort_keys=True)}")
        if unexplained:
            lines.extend(["", "## Unexplained Outcomes", ""])
            lines.append(f"- winners: {json.dumps(unexplained.get('winners', []), sort_keys=True)}")
            lines.append(f"- losers: {json.dumps(unexplained.get('losers', []), sort_keys=True)}")
        lines.extend(
            [
                "",
            "## Top Candidates",
            "",
            ]
        )
        if not session.candidate_frontier:
            lines.append("- None.")
        else:
            for candidate in session.candidate_frontier:
                lines.extend(
                    [
                        f"- {candidate.label}: {candidate.evidence_summary}",
                        f"  Risks: {', '.join(candidate.main_risks) if candidate.main_risks else 'none recorded'}",
                        f"  Promotion: {json.dumps(candidate.metadata.get('promotion', {}), sort_keys=True)}",
                    ]
                )
        return "\n".join(lines)

    def _should_run_round_aware(self, session: SessionState, payload: Dict[str, Any], has_candidates: bool) -> bool:
        if self._is_round3_session(session):
            return False
        should_run = payload.get("run_round_aware")
        if should_run is None:
            should_run = session.constraints.get("run_round_aware")
        if should_run is None:
            should_run = session.session_role != "generator" and has_candidates
        return bool(should_run and has_candidates)

    def _run_round_aware_batch(
        self,
        session: SessionState,
        candidate_labels: List[str],
        source_context: str,
    ) -> Dict[str, Any]:
        candidate_preflight = self._candidate_preflight_filter_labels(
            session,
            candidate_labels,
            source_context=f"{source_context}:round_aware",
        )
        candidate_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
        if not candidate_labels:
            raise ValueError("candidate preflight blocked every round-aware candidate")
        cache_descriptor = self._round_aware_cache_descriptor(session, candidate_labels)
        cache_key = str(cache_descriptor["cache_key"])
        cache_hit = self._load_cached_eval_artifact(
            "round_aware",
            cache_key,
            policy_session=session,
            consumer_session_id=session.session_id,
            source_context=source_context,
            requested_descriptor=cache_descriptor,
        )
        merged = False
        if cache_hit is not None:
            command = ["cache_hit", "round_aware", cache_key]
            artifact, artifact_path, merged = self._persist_round_aware_artifact(
                session,
                cache_hit["artifact"],
                incoming_path=cache_hit["cache_artifact_path"],
                source="fresh_evaluation",
            )
            cache_metadata = {
                "status": "hit",
                "cache_hit": True,
                "cache_key": cache_key,
                "cache_artifact_path": str(cache_hit["cache_artifact_path"]),
                "selected_candidates": list(cache_hit["metadata"].get("selected_candidates", cache_descriptor["selected_candidates"])),
                "selected_candidate_count": int(cache_hit["metadata"].get("selected_candidate_count", cache_descriptor["selected_candidate_count"])),
                "selected_candidate_fingerprint": str(
                    cache_hit["metadata"].get("selected_candidate_fingerprint", cache_descriptor["selected_candidate_fingerprint"])
                ),
                "candidate_signatures": cache_hit["metadata"].get("candidate_signatures", cache_descriptor["candidate_signatures"]),
            }
        else:
            raw_artifact_path = self.store.artifact_dir(session.session_id) / "round_aware_lane_approval_raw.json"
            command = self._build_round_aware_command(session, raw_artifact_path, candidate_labels)
            self._run_command(command, timeout_seconds=self._command_timeout(session))
            artifact, artifact_path, merged = self._persist_round_aware_artifact(
                session,
                json.loads(raw_artifact_path.read_text()),
                incoming_path=raw_artifact_path,
                source="fresh_evaluation",
            )
            cache_metadata = {
                "status": "miss",
                "cache_hit": False,
                "cache_key": cache_key,
                "selected_candidates": list(cache_descriptor["selected_candidates"]),
                "selected_candidate_count": int(cache_descriptor["selected_candidate_count"]),
                "selected_candidate_fingerprint": str(cache_descriptor["selected_candidate_fingerprint"]),
                "candidate_signatures": list(cache_descriptor["candidate_signatures"]),
                "execution_fingerprint": str(cache_descriptor["fingerprint"]),
                "producer_session_id": session.session_id,
                "producer_source_context": source_context,
            }
            stored_cache = self._store_cached_eval_artifact(
                "round_aware",
                cache_key,
                artifact,
                source_path=artifact_path,
                cache_metadata=cache_metadata,
                policy_session=session,
            )
            cache_metadata.update(stored_cache.get("metadata", {}))
            cache_metadata["cache_artifact_path"] = str(stored_cache["artifact_path"])
        report_summary = summarize_round_aware(artifact)
        tested_count = len(self._round_aware_tested_labels(artifact))
        validation_baseline = self._validation_baseline_for_paths({"round_aware_lane_approval": str(artifact_path)})
        session.evidence_snapshots["round_aware"] = {
            "artifact_paths": {"round_aware_lane_approval": str(artifact_path)},
            **report_summary,
            "source": "fresh_evaluation",
            "gate": "bulk_gate",
            "dataset_scope": dict(session.dataset_scope),
            "selected_candidates": list(candidate_labels),
            "candidate_preflight": candidate_preflight,
            "source_context": source_context,
            "cache_metadata": cache_metadata,
        }
        self._stamp_snapshot_artifacts(
            session,
            "round_aware",
            {"round_aware_lane_approval": str(artifact_path)},
            artifact_type="round_aware",
            source="fresh_evaluation",
            validation_baseline=validation_baseline,
        )
        session.experiments.append(
            self._new_experiment_record(
                session,
                experiment_kind="round_aware_lane_approval",
                fingerprint=str(cache_descriptor["fingerprint"]),
                command=command,
                script_path=str(SCRIPTS / "run_round_aware_lane_approval.py"),
                artifact_paths={"round_aware_lane_approval": str(artifact_path)},
                summary=(
                    f"{'Reused cached' if cache_metadata.get('cache_hit') else 'Round-aware evaluated'} "
                    f"{tested_count} tested candidates from {source_context}."
                    + (" Merged with prior round-aware evidence." if merged else "")
                ),
                validation_baseline=validation_baseline,
                cache_metadata=cache_metadata,
            )
        )
        self._attach_round_aware_reports(session, artifact)
        self._record_round_aware_metrics(
            session,
            artifact,
            artifact_path=str(artifact_path),
            source="fresh_evaluation",
        )
        summary = (
            f"{'Reused cached' if cache_metadata.get('cache_hit') else 'Ran'} round-aware lane approval on {tested_count} tested candidates; "
            f"verdicts {report_summary['verdict_counts']}."
        )
        return {
            "artifact": artifact,
            "artifact_path": artifact_path,
            "cache_metadata": cache_metadata,
            "summary": summary,
        }

    def _shortlist_labels_from_round_aware(
        self,
        artifact: Dict[str, Any],
        candidate_labels: List[str],
        limit: int,
    ) -> List[str]:
        verdict_priority = {
            "portable_upgrade": 4,
            "self_check_pass": 3,
            "needs_human_review": 2,
            "round2_specialist": 1,
            "indistinguishable_local": 0,
            "reject_local": -5,
        }
        ranked: List[tuple[tuple[float, float, str], str]] = []
        for report in artifact.get("candidate_reports", []):
            label = str(report.get("label") or "")
            if not label:
                continue
            verdict = str(report.get("recommendation", {}).get("verdict") or "")
            if verdict == "reject_local":
                continue
            round_2 = report.get("round_summaries", {}).get("ROUND_2", {})
            total_delta = round_2.get("worst_total_pnl_delta")
            sort_key = (
                float(verdict_priority.get(verdict, 0)),
                float(total_delta if total_delta is not None else -1e9),
                label,
            )
            ranked.append((sort_key, label))
        ranked.sort(reverse=True)
        selected = [label for _, label in ranked[: max(1, limit)]]
        if selected:
            return selected
        return list(candidate_labels[: max(1, limit)])

    def _run_idea_library_refresh(
        self,
        session: SessionState,
        candidate_labels: List[str],
        source_context: str,
    ) -> Dict[str, Any]:
        candidate_preflight = self._candidate_preflight_filter_labels(
            session,
            candidate_labels,
            source_context=f"{source_context}:idea_library",
        )
        candidate_labels = list(candidate_preflight.get("eligible_candidate_labels", []))
        if not candidate_labels:
            raise ValueError("candidate preflight blocked every idea-library candidate")
        cache_descriptor = self._idea_library_cache_descriptor(session, candidate_labels)
        cache_key = str(cache_descriptor["cache_key"])
        cache_hit = self._load_cached_eval_artifact(
            "idea_library",
            cache_key,
            policy_session=session,
            consumer_session_id=session.session_id,
            source_context=source_context,
            requested_descriptor=cache_descriptor,
        )
        if cache_hit is not None:
            command = ["cache_hit", "idea_library", cache_key]
            artifact = normalize_idea_library_artifact(cache_hit["artifact"])
            artifact_path = self._persist_idea_library_artifact(session, artifact)
            cache_metadata = {
                "status": "hit",
                "cache_hit": True,
                "cache_key": cache_key,
                "cache_artifact_path": str(cache_hit["cache_artifact_path"]),
                "selected_candidates": list(cache_hit["metadata"].get("selected_candidates", cache_descriptor["selected_candidates"])),
                "selected_candidate_count": int(cache_hit["metadata"].get("selected_candidate_count", cache_descriptor["selected_candidate_count"])),
                "selected_candidate_fingerprint": str(
                    cache_hit["metadata"].get("selected_candidate_fingerprint", cache_descriptor["selected_candidate_fingerprint"])
                ),
                "candidate_signatures": cache_hit["metadata"].get("candidate_signatures", cache_descriptor["candidate_signatures"]),
            }
        else:
            raw_artifact_path = self.store.artifact_dir(session.session_id) / "idea_library_summary_raw.json"
            command = self._build_idea_library_command(session, raw_artifact_path, candidate_labels)
            self._run_command(command, timeout_seconds=self._command_timeout(session))
            artifact = normalize_idea_library_artifact(json.loads(raw_artifact_path.read_text()))
            artifact_path = self._persist_idea_library_artifact(session, artifact)
            cache_metadata = {
                "status": "miss",
                "cache_hit": False,
                "cache_key": cache_key,
                "selected_candidates": list(cache_descriptor["selected_candidates"]),
                "selected_candidate_count": int(cache_descriptor["selected_candidate_count"]),
                "selected_candidate_fingerprint": str(cache_descriptor["selected_candidate_fingerprint"]),
                "candidate_signatures": list(cache_descriptor["candidate_signatures"]),
                "execution_fingerprint": str(cache_descriptor["fingerprint"]),
                "producer_session_id": session.session_id,
                "producer_source_context": source_context,
            }
            stored_cache = self._store_cached_eval_artifact(
                "idea_library",
                cache_key,
                artifact,
                source_path=artifact_path,
                cache_metadata=cache_metadata,
                policy_session=session,
            )
            cache_metadata.update(stored_cache.get("metadata", {}))
            cache_metadata["cache_artifact_path"] = str(stored_cache["artifact_path"])
        tested_count = len(self._idea_library_tested_labels(artifact))
        validation_baseline = self._validation_baseline_for_paths({"idea_library_summary": str(artifact_path)})
        return {
            "artifact": artifact,
            "artifact_paths": {"idea_library_summary": str(artifact_path)},
            "source_summary": (
                f"{'Reused cached' if cache_metadata.get('cache_hit') else 'Ran fresh'} idea-library evaluation on "
                f"{tested_count} tested candidates from {source_context}."
            ),
            "fingerprint": str(cache_descriptor["fingerprint"]),
            "command": command,
            "validation_baseline": validation_baseline,
            "cache_metadata": cache_metadata,
            "candidate_preflight": candidate_preflight,
        }

    def _maybe_run_round_aware(self, session: SessionState, payload: Dict[str, Any], refresh_requested: bool) -> Optional[str]:
        should_run = self._should_run_round_aware(session, payload, bool(session.candidate_frontier))
        existing = session.evidence_snapshots.get("round_aware")
        if not should_run or (existing and not refresh_requested):
            return None

        candidate_labels = self._resolve_candidate_label_inputs(
            payload.get("round_aware_candidate_labels")
            or payload.get("round_aware_candidate_label_path")
            or session.constraints.get("round_aware_candidate_labels")
            or session.constraints.get("round_aware_candidate_label_path")
            or []
        )
        if not candidate_labels:
            candidate_labels = [candidate.label for candidate in session.candidate_frontier[: max(1, min(3, session.max_candidates_per_batch))]]
        return self._run_round_aware_batch(session, candidate_labels, source_context="frontier_refresh")["summary"]

    def _maybe_run_official_batch(self, session: SessionState, payload: Dict[str, Any], refresh_requested: bool) -> Optional[str]:
        run_ids = list(payload.get("official_run_ids") or session.constraints.get("official_run_ids") or self._numeric_baseline_ids(session))
        should_run = payload.get("run_official_batch")
        if should_run is None:
            should_run = session.constraints.get("run_official_batch")
        if should_run is None:
            should_run = bool(run_ids)
        existing = session.evidence_snapshots.get("official_batch")
        if not should_run or not run_ids or (existing and not refresh_requested):
            return None

        logs_root = Path(payload.get("official_logs_root") or session.constraints.get("official_logs_root") or DEFAULT_OFFICIAL_LOGS_ROOT)
        artifact_path = self.store.artifact_dir(session.session_id) / "official_batch_score.json"
        command = self._build_official_batch_command(artifact_path, run_ids, logs_root)
        self._run_command(command, timeout_seconds=max(120.0, self._command_timeout(session) / 4.0))
        artifact = normalize_official_batch_artifact(json.loads(artifact_path.read_text()))
        summary = summarize_official_batch(artifact)
        session.evidence_snapshots["official_batch"] = {
            "artifact_paths": {"official_batch_score": str(artifact_path)},
            "ids": run_ids,
            **summary,
        }
        self._stamp_snapshot_artifacts(
            session,
            "official_batch",
            {"official_batch_score": str(artifact_path)},
            artifact_type="official_batch",
            source="fresh_evaluation",
        )
        experiment = self._new_experiment_record(
            session,
            experiment_kind="official_batch_score",
            fingerprint=self.store.compute_experiment_fingerprint(
                SCRIPTS / "score_official_batch.py",
                {"ids": run_ids, "logs_root": str(logs_root), "command": command[2:]},
                session.dataset_scope,
            ),
            command=command,
            script_path=str(SCRIPTS / "score_official_batch.py"),
            artifact_paths={"official_batch_score": str(artifact_path)},
            summary=f"Official batch scored {summary['run_count']} runs.",
        )
        session.experiments.append(experiment)
        return (
            f"Scored official batch with {summary['run_count']} runs; "
            f"median profit {summary['median_profit']}; q1-like profit {summary['q1_like_profit']}."
        )

    def _attach_round_aware_reports(self, session: SessionState, artifact: Dict[str, Any]) -> None:
        report_map = {report.get("label"): report for report in artifact.get("candidate_reports", [])}
        selected_days = self._dataset_scope_holdout_days(session)
        holdout_days = self._dataset_scope_holdout_days(session)
        holdout_configured = bool(holdout_days)
        for candidate in session.candidate_frontier:
            report = report_map.get(candidate.label)
            if report is None:
                continue
            recommendation = report.get("recommendation", {})
            round_snapshot = {
                "verdict": recommendation.get("verdict"),
                "reasons": recommendation.get("reasons", []),
                "round2_worst_total_pnl_delta": report.get("round_summaries", {}).get("ROUND_2", {}).get("worst_total_pnl_delta"),
                "source": "fresh_round_aware",
                "selected_days": selected_days,
                "holdout_days": holdout_days,
                "holdout_required": holdout_configured,
                "holdout_pass": bool(
                    holdout_configured
                    and recommendation.get("verdict") in {"portable_upgrade", "self_check_pass"}
                    and selected_days == holdout_days
                ),
            }
            candidate.metadata["round_aware"] = round_snapshot
            if holdout_configured:
                candidate.metadata["holdout_round_aware"] = dict(round_snapshot)
            if recommendation.get("verdict") == "reject_local":
                candidate.main_risks = self._dedupe(candidate.main_risks + recommendation.get("reasons", []))
            candidate.evidence_summary = f"{candidate.evidence_summary} Round-aware verdict {recommendation.get('verdict', 'unknown')}."

    def _apply_motif_panel_to_generated_batch(
        self,
        session: SessionState,
        variants: List[Dict[str, Any]],
        batch_index: int,
        source: str,
    ) -> str:
        supported_specs = []
        parent_labels_by_candidate: Dict[str, List[str]] = {}
        for variant in variants:
            label = variant.get("label")
            spec = self.candidate_registry.get(str(label)) if label else None
            if spec is None or spec.kind not in {"motif_combo", "motif_ablation", "structural_blend", "structural_isolate", "structural_ablation"}:
                continue
            supported_specs.append(spec)
            parent_labels_by_candidate[spec.label] = [str(item) for item in variant.get("parent_labels", []) if item]
        if not supported_specs:
            return "Attribution panel skipped: no supported variants."

        batch_id = (
            str(session.generated_batches[batch_index].get("batch_id"))
            if 0 <= batch_index < len(session.generated_batches)
            else source
        )
        artifact_path = self.store.artifact_dir(session.session_id) / f"motif_activation_panel_{batch_id}.json"
        try:
            from .motif_panel import run_motif_activation_panel

            artifact = run_motif_activation_panel(
                supported_specs,
                output_path=artifact_path,
                parent_labels_by_candidate=parent_labels_by_candidate,
            )
        except Exception as exc:
            degraded_candidates = {
                spec.label: {
                    "decision": "degraded",
                    "eligible_for_replay": False,
                    "panel_scope": "generated",
                    "panel_status": "degraded",
                    "parent_labels": parent_labels_by_candidate.get(spec.label, []),
                    "fail_reasons": ["panel_degraded"],
                    "comparison_to_parents": {},
                    "degraded": True,
                    "gate_blocked": True,
                    "degradation_reasons": ["panel_degraded"],
                    "error": str(exc),
                }
                for spec in supported_specs
            }
            session.evidence_snapshots["motif_activation_panel"] = {
                "artifact_paths": {"motif_activation_panel": str(artifact_path)},
                "candidate_count": len(supported_specs),
                "decision_counts": {"degraded": len(supported_specs)},
                "error": str(exc),
                "candidates": degraded_candidates,
            }
            self._stamp_snapshot_artifacts(
                session,
                "motif_activation_panel",
                {"motif_activation_panel": str(artifact_path)},
                artifact_type="motif_activation_panel",
                source="fresh_evaluation",
            )
            for variant in variants:
                label = str(variant.get("label") or "")
                if label in degraded_candidates:
                    variant["motif_activation_panel"] = dict(degraded_candidates[label])
                    variant["panel_pass"] = False
                    variant["panel_eligible_for_replay"] = False
            return "Attribution panel degraded; trust gate tightened."

        candidate_map = artifact.get("candidates", {})
        compact_candidates = {
            label: self._compact_motif_panel_result(result)
            for label, result in candidate_map.items()
        }
        session.evidence_snapshots["motif_activation_panel"] = {
            "artifact_paths": {"motif_activation_panel": str(artifact_path)},
            "candidate_count": artifact.get("candidate_count", len(supported_specs)),
            "decision_counts": artifact.get("decision_counts", {}),
            "panel_version": artifact.get("panel_version"),
            "report_fingerprint": artifact.get("report_fingerprint"),
            "fixture_summary": artifact.get("fixture_summary", {}),
            "candidates": compact_candidates,
        }
        self._stamp_snapshot_artifacts(
            session,
            "motif_activation_panel",
            {"motif_activation_panel": str(artifact_path)},
            artifact_type="motif_activation_panel",
            source="fresh_evaluation",
        )
        session.experiments.append(
            self._new_experiment_record(
                session,
                experiment_kind="motif_activation_panel",
                fingerprint=self.store.compute_experiment_fingerprint(
                    ROOT / "prosperity_research" / "motif_panel.py",
                    {
                        "candidate_labels": [spec.label for spec in supported_specs],
                        "source": source,
                    },
                    session.dataset_scope,
                ),
                command=["internal", "motif_activation_panel", source, *[spec.label for spec in supported_specs]],
                script_path=str(ROOT / "prosperity_research" / "motif_panel.py"),
                artifact_paths={"motif_activation_panel": str(artifact_path)},
                summary=f"Attribution panel evaluated {len(supported_specs)} generated candidates.",
            )
        )

        if 0 <= batch_index < len(session.generated_batches):
            batch = session.generated_batches[batch_index]
            blocked_labels = set(str(label) for label in batch.get("preflight_blocked_candidate_labels", []) if label)
            base_candidate_labels = [
                str(label)
                for label in (batch.get("eligible_candidate_labels") or batch.get("candidate_labels", []))
                if label and str(label) not in blocked_labels
            ]
            eligible_labels = [
                label
                for label in base_candidate_labels
                if compact_candidates.get(label, {}).get("eligible_for_replay", True)
            ]
            review_labels = [
                label
                for label in eligible_labels
                if compact_candidates.get(label, {}).get("decision") == "review"
            ]
            pass_labels = [
                label
                for label in eligible_labels
                if compact_candidates.get(label, {}).get("decision") == "pass"
            ]
            rejected_labels = [
                label
                for label in batch.get("candidate_labels", [])
                if str(label) in blocked_labels or compact_candidates.get(label, {}).get("decision") == "reject"
            ]
            batch["eligible_candidate_labels"] = pass_labels or eligible_labels
            batch["review_candidate_labels"] = review_labels
            batch["rejected_candidate_labels"] = rejected_labels
            batch["motif_activation_panel"] = {
                "decision_counts": artifact.get("decision_counts", {}),
                "candidates": compact_candidates,
            }
            proposal_map = {str(item.get("label")): item for item in batch.get("proposals", [])}
            for label, result in compact_candidates.items():
                if label in proposal_map:
                    proposal_map[label]["motif_activation_panel"] = result
                    proposal_map[label]["panel_pass"] = result.get("decision") == "pass"
                    proposal_map[label]["panel_eligible_for_replay"] = result.get("eligible_for_replay", True)
                for variant in variants:
                    if variant.get("label") == label:
                        variant["motif_activation_panel"] = result
                        variant["panel_pass"] = result.get("decision") == "pass"
                        variant["panel_eligible_for_replay"] = result.get("eligible_for_replay", True)

        decision_counts = artifact.get("decision_counts", {})
        return f"Attribution panel verdicts {decision_counts}."

    def _compact_motif_panel_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "decision": result.get("decision"),
            "eligible_for_replay": result.get("eligible_for_replay", True),
            "panel_scope": result.get("panel_scope"),
            "panel_status": result.get("panel_status"),
            "degraded": result.get("degraded", False),
            "gate_blocked": result.get("gate_blocked", False),
            "degradation_reasons": result.get("degradation_reasons", []),
            "parent_labels": result.get("parent_labels", []),
            "activation_rate": result.get("activation_rate"),
            "containment_rate": result.get("containment_rate"),
            "cross_product_containment_rate": result.get("cross_product_containment_rate"),
            "fail_reasons": result.get("fail_reasons", []),
            "comparison_to_parents": result.get("comparison_to_parents", {}),
        }

    def _motif_panel_results(self, session: SessionState) -> Dict[str, Dict[str, Any]]:
        snapshot = session.evidence_snapshots.get("motif_activation_panel", {})
        candidates = snapshot.get("candidates", {})
        return {
            str(label): dict(result)
            for label, result in candidates.items()
            if isinstance(result, dict)
        }

    def _attach_motif_panel_reports(self, session: SessionState) -> None:
        panel_results = self._motif_panel_results(session)
        if not panel_results:
            return
        for candidate in session.candidate_frontier:
            result = panel_results.get(candidate.label)
            if result is None:
                continue
            candidate.metadata["motif_activation_panel"] = result
            if result.get("fail_reasons"):
                candidate.main_risks = self._dedupe(candidate.main_risks + list(result.get("fail_reasons", [])))
            candidate.evidence_summary = (
                f"{candidate.evidence_summary} Motif panel {result.get('decision', 'unknown')}"
                f" activation {result.get('activation_rate', 0.0):.2f}"
                f" containment {result.get('containment_rate', 0.0):.2f}."
            )

    def _apply_promotion_gate(self, session: SessionState) -> str:
        official_records = session.evidence_snapshots.get("official_records", {})
        decisions: List[Dict[str, Any]] = []
        veto_counts: Dict[str, int] = {}
        holdout_required = bool(self._dataset_scope_holdout_days(session))
        round_name = self._dataset_scope_round(session)
        official_policy = promotion_policy_for_round(self.official_promotion_calibration, round_name)
        for candidate in session.candidate_frontier:
            official_record = official_records.get(candidate.label) or candidate.metadata.get("historical_official")
            candidate.metadata["holdout_required"] = holdout_required
            candidate.metadata["holdout_days"] = self._dataset_scope_holdout_days(session)
            decision = evaluate_promotion(
                asdict(candidate),
                official_record,
                self.official_promotion_calibration,
                round_name=round_name,
            )
            replay_disqualification = self._candidate_replay_disqualification(session, candidate.label)
            if replay_disqualification is not None and decision.get("decision") in {
                "promote",
                "wait_official",
                "review",
                "hold",
            }:
                veto = {
                    "code": "latest_replay_gate_failed",
                    "reason": replay_disqualification.get("reason"),
                    "source": replay_disqualification.get("source"),
                    "batch_kind": replay_disqualification.get("batch_kind"),
                }
                decision = {
                    **decision,
                    "decision": "reject",
                    "reasons": self._dedupe(list(decision.get("reasons", [])) + ["latest_replay_gate_failed"]),
                    "checks": {
                        **(decision.get("checks", {}) if isinstance(decision.get("checks"), dict) else {}),
                        "latest_replay_gate_pass": False,
                    },
                    "vetoes": list(decision.get("vetoes", [])) + [veto],
                }
                candidate.metadata["replay_gate_disqualification"] = replay_disqualification
            candidate.metadata["promotion"] = decision
            candidate.metadata["trust_vetoes"] = decision.get("vetoes", [])
            for veto in decision.get("vetoes", []):
                code = str(veto.get("code") or "")
                if code:
                    veto_counts[code] = veto_counts.get(code, 0) + 1
            decisions.append({"label": candidate.label, **decision})
        summary = summarize_promotion(decisions)
        canonical_frontier = self._canonical_frontier_snapshot(session)
        session.evidence_snapshots["promotion_gate"] = {
            **summary,
            "top_candidates": {item["label"]: item["decision"] for item in decisions},
            "official_calibration_path": str(DEFAULT_OFFICIAL_PROMOTION_CALIBRATION),
            "official_calibration_kind": self.official_promotion_calibration.get("calibration_kind"),
            "official_calibration_round": round_name,
            "official_calibration_policy": official_policy,
            "veto_counts": veto_counts,
            "canonical_frontier": canonical_frontier,
        }
        session.evidence_snapshots["canonical_frontier"] = canonical_frontier
        if not decisions:
            return ""
        promoted = [item["label"] for item in decisions if item["decision"] == "promote"]
        waiting = [item["label"] for item in decisions if item["decision"] == "wait_official"]
        if promoted:
            return f"Promotion gate passed for {', '.join(promoted)}."
        if waiting:
            return f"Promotion gate waiting on official evidence for {', '.join(waiting)}."
        return f"Promotion gate decision counts {summary['decision_counts']}."

    def _apply_replay_gate_demotions(self, session: SessionState) -> bool:
        changed = False
        for candidate in session.candidate_frontier:
            disqualification = self._candidate_replay_disqualification(session, candidate.label)
            if disqualification is None:
                continue
            promotion = candidate.metadata.get("promotion", {}) if isinstance(candidate.metadata.get("promotion"), dict) else {}
            if promotion.get("decision") == "reject" and candidate.metadata.get("replay_gate_disqualification") == disqualification:
                continue
            if promotion.get("decision") in {"promote", "wait_official", "review", "hold", None, ""}:
                veto = {
                    "code": "latest_replay_gate_failed",
                    "reason": disqualification.get("reason"),
                    "source": disqualification.get("source"),
                    "batch_kind": disqualification.get("batch_kind"),
                }
                candidate.metadata["promotion"] = {
                    **promotion,
                    "decision": "reject",
                    "reasons": self._dedupe(list(promotion.get("reasons", [])) + ["latest_replay_gate_failed"]),
                    "checks": {
                        **(promotion.get("checks", {}) if isinstance(promotion.get("checks"), dict) else {}),
                        "latest_replay_gate_pass": False,
                    },
                    "vetoes": list(promotion.get("vetoes", [])) + [veto],
                }
                candidate.metadata["replay_gate_disqualification"] = disqualification
                candidate.metadata["trust_vetoes"] = candidate.metadata["promotion"].get("vetoes", [])
                changed = True
        return changed

    def _visible_candidate_frontier(self, session: SessionState) -> List[CandidateRecord]:
        candidates = [
            candidate
            for candidate in session.candidate_frontier
            if self._candidate_replay_disqualification(session, candidate.label) is None
        ]
        return sorted(
            candidates,
            key=lambda candidate: (
                float(self._alpha_autoresearch_candidate_score(candidate).get("robust_score", 0.0)),
                str(candidate.label),
            ),
            reverse=True,
        )

    def _candidate_replay_disqualification(self, session: SessionState, label: str) -> Optional[Dict[str, Any]]:
        outcomes = self._replay_gate_outcomes_by_label(session)
        outcome = outcomes.get(str(label))
        if not outcome:
            return None
        if outcome.get("pass") is False or outcome.get("hard_safety_pass") is False:
            waiver = self._candidate_replay_gate_baseline_waiver(session, label, outcome)
            if waiver is not None:
                return None
            return {
                "reason": "latest completed replay gate failed",
                "label": str(label),
                **outcome,
            }
        return None

    def _candidate_replay_gate_baseline_waiver(
        self,
        session: SessionState,
        label: str,
        outcome: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if self._dataset_scope_round(session) != "ROUND_5":
            return None
        if outcome is None:
            outcome = self._replay_gate_outcomes_by_label(session).get(str(label))
        if not outcome or not (outcome.get("pass") is False or outcome.get("hard_safety_pass") is False):
            return None
        summary = outcome.get("metric_summary", {}) if isinstance(outcome.get("metric_summary"), dict) else {}
        if summary.get("official_short_horizon") is not True:
            return None
        candidate_signature = list(summary.get("product_holdout_failure_signature") or [])
        if not candidate_signature:
            return None
        baseline_summary = self._round5_baseline_short_replay_summary(session)
        if not baseline_summary:
            return None
        baseline_signature = list(baseline_summary.get("product_holdout_failure_signature") or [])
        candidate_keys = self._failure_signature_keyset(candidate_signature)
        baseline_keys = self._failure_signature_keyset(baseline_signature)
        if not candidate_keys or not candidate_keys.issubset(baseline_keys):
            return None

        def metric_value(metric: Any, key: str) -> Optional[float]:
            if not isinstance(metric, dict) or key not in metric:
                return None
            try:
                return float(metric.get(key) or 0.0)
            except (TypeError, ValueError):
                return None

        baseline_by_key = {
            (
                str(item.get("product") or ""),
                tuple(str(reason) for reason in list(item.get("failure_reasons") or [])),
            ): item
            for item in baseline_signature
        }
        for item in candidate_signature:
            key = (
                str(item.get("product") or ""),
                tuple(str(reason) for reason in list(item.get("failure_reasons") or [])),
            )
            baseline_item = baseline_by_key.get(key, {})
            candidate_product_pnl = metric_value(item, "product_pnl")
            baseline_product_pnl = metric_value(baseline_item, "product_pnl")
            if candidate_product_pnl is not None and baseline_product_pnl is not None and candidate_product_pnl < baseline_product_pnl:
                return None
            candidate_product_dd = metric_value(item, "product_max_drawdown")
            baseline_product_dd = metric_value(baseline_item, "product_max_drawdown")
            if candidate_product_dd is not None and baseline_product_dd is not None and candidate_product_dd > baseline_product_dd:
                return None
            candidate_end_abs = abs(metric_value(item, "end_position") or 0.0)
            baseline_end_abs = abs(metric_value(baseline_item, "end_position") or 0.0)
            if candidate_end_abs and baseline_end_abs and candidate_end_abs > baseline_end_abs:
                return None
            candidate_abs_sum = metric_value(item, "end_position_abs_sum")
            baseline_abs_sum = metric_value(baseline_item, "end_position_abs_sum")
            if candidate_abs_sum is not None and baseline_abs_sum is not None and candidate_abs_sum > baseline_abs_sum:
                return None

        candidate_q25 = summary.get("q25") if isinstance(summary.get("q25"), dict) else {}
        baseline_q25 = baseline_summary.get("q25") if isinstance(baseline_summary.get("q25"), dict) else {}
        candidate_pnl = metric_value(candidate_q25, "final_total_pnl")
        baseline_pnl = metric_value(baseline_q25, "final_total_pnl")
        if candidate_pnl is not None and baseline_pnl is not None and candidate_pnl < baseline_pnl:
            return None
        candidate_dd = metric_value(candidate_q25, "max_day_drawdown")
        baseline_dd = metric_value(baseline_q25, "max_day_drawdown")
        if candidate_dd is not None and baseline_dd is not None and candidate_dd > baseline_dd:
            return None
        return {
            "waiver_kind": "baseline_equivalent_official_short_product_holdout",
            "label": str(label),
            "source": outcome.get("source"),
            "artifact_path": outcome.get("artifact_path"),
            "candidate_failure_signature": candidate_signature,
            "baseline_failure_signature": baseline_signature,
            "candidate_q25": candidate_q25,
            "baseline_q25": baseline_q25,
            "reason": (
                "ROUND_5 official-short replay failed only on product-holdout signatures "
                "already present in the baseline, with no worse q25 PnL/drawdown."
            ),
        }

    def _round5_baseline_short_replay_summary(self, session: SessionState) -> Optional[Dict[str, Any]]:
        snapshot = session.evidence_snapshots.get("round5_replay_batch", {})
        if not isinstance(snapshot, dict) or not snapshot:
            return None
        candidate_label = str(snapshot.get("candidate_label") or "")
        candidate_path = str(snapshot.get("candidate_path") or "")
        if candidate_label not in {"anchor_reference", "algorithm", "algorithm.py"} and not candidate_path.endswith("algorithm.py"):
            return None
        summary = self._replay_candidate_metric_summary(snapshot)
        if summary.get("official_short_horizon") is not True:
            return None
        if summary.get("pass") is not False and summary.get("hard_safety_pass") is not False:
            return None
        if not summary.get("product_holdout_failure_signature"):
            return None
        return summary

    def _replay_gate_outcomes_by_label(self, session: SessionState) -> Dict[str, Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for snapshot_key, batch_kind in (
            ("round3_replay_candidates", "round3_replay_candidate_sweep"),
            ("round4_replay_candidates", "round4_replay_candidate_sweep"),
            ("round5_replay_candidates", "round5_replay_candidate_sweep"),
        ):
            snapshot = session.evidence_snapshots.get(snapshot_key, {})
            if isinstance(snapshot, dict) and snapshot:
                row = self._replay_metrics_row_from_snapshot(snapshot, batch_kind=batch_kind)
                row["source"] = snapshot_key
                rows.append(row)
        index = session.evidence_snapshots.get("replay_metrics_index", {})
        if isinstance(index, dict):
            for row in index.get("rows", []):
                if isinstance(row, dict):
                    rows.append(dict(row))
        rows.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("generated_at") or ""),
                str(item.get("artifact_path") or ""),
            )
        )
        outcomes: Dict[str, Dict[str, Any]] = {}
        for row in rows:
            batch_kind = str(row.get("batch_kind") or "")
            source = str(row.get("source") or "replay_metrics_index")
            summaries_by_label = (
                row.get("candidate_metric_summaries_by_label", {})
                if isinstance(row.get("candidate_metric_summaries_by_label"), dict)
                else {}
            )
            for label in row.get("replay_gate_pass_labels", []) if isinstance(row.get("replay_gate_pass_labels"), list) else []:
                outcomes[str(label)] = {
                    "pass": True,
                    "hard_safety_pass": True,
                    "source": source,
                    "batch_kind": batch_kind,
                    "artifact_path": row.get("artifact_path"),
                    "updated_at": row.get("updated_at") or row.get("generated_at"),
                    "metric_summary": summaries_by_label.get(str(label), {}),
                }
            for label in row.get("replay_gate_fail_labels", []) if isinstance(row.get("replay_gate_fail_labels"), list) else []:
                outcomes[str(label)] = {
                    "pass": False,
                    "hard_safety_pass": False,
                    "source": source,
                    "batch_kind": batch_kind,
                    "artifact_path": row.get("artifact_path"),
                    "updated_at": row.get("updated_at") or row.get("generated_at"),
                    "metric_summary": summaries_by_label.get(str(label), {}),
                }
        return outcomes

    def _official_rerun_bundle(
        self,
        session: SessionState,
        *,
        limit: int,
        persist: bool,
        logs_root: Optional[Path] = None,
        baseline_run_ids: Optional[List[str]] = None,
        candidate_labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        logs_root = logs_root or DEFAULT_OFFICIAL_LOGS_ROOT
        requested_labels = self._dedupe(candidate_labels or [])
        requested_label_set = set(requested_labels)
        latest_replay_shortlist_ranks = self._latest_completed_replay_shortlist_ranks(session)
        waiting_frontier: List[tuple[int, CandidateRecord]] = []
        skipped_unregistered: List[str] = []
        skipped_replay_gate: List[str] = []
        skipped_upload_unsafe: List[Dict[str, Any]] = []
        baseline_equivalent_replay_waivers: Dict[str, Dict[str, Any]] = {}
        official_upload_preflights: Dict[str, Dict[str, Any]] = {}
        for rank, candidate in enumerate(session.candidate_frontier, start=1):
            if requested_label_set and candidate.label not in requested_label_set:
                continue
            promotion = candidate.metadata.get("promotion", {})
            replay_disqualification = self._candidate_replay_disqualification(session, candidate.label)
            if replay_disqualification is not None:
                skipped_replay_gate.append(candidate.label)
                continue
            replay_waiver = self._candidate_replay_gate_baseline_waiver(session, candidate.label)
            if replay_waiver is not None:
                baseline_equivalent_replay_waivers[candidate.label] = replay_waiver
            promotion_decision = promotion.get("decision")
            replay_reject_waived = (
                bool(requested_label_set)
                and replay_waiver is not None
                and promotion_decision == "reject"
                and "latest_replay_gate_failed" in list(promotion.get("reasons", []))
            )
            if promotion_decision != "wait_official" and not replay_reject_waived:
                continue
            spec = self.candidate_registry.get(candidate.label)
            if spec is None:
                skipped_unregistered.append(candidate.label)
                continue
            upload_block = self._candidate_official_upload_block_for_spec(spec)
            if upload_block is not None:
                skipped_upload_unsafe.append(upload_block)
                continue
            official_upload_preflights[candidate.label] = self._candidate_preflight_result_for_spec(
                spec,
                require_official_upload_safe=True,
            )
            waiting_frontier.append((rank, candidate))
        eligible_waiting_frontier = list(waiting_frontier)
        robust_ranked_frontier = sorted(
            eligible_waiting_frontier,
            key=lambda item: self._official_rerun_bundle_robust_rank_key(item[0], item[1]),
            reverse=True,
        )
        low_order_replay_ranked_frontier = sorted(
            eligible_waiting_frontier,
            key=lambda item: self._official_rerun_bundle_low_order_replay_rank_key(
                item[0],
                item[1],
                replay_shortlist_rank=latest_replay_shortlist_ranks.get(item[1].label),
            ),
            reverse=True,
        )
        robust_rank_by_label = {candidate.label: index for index, (_, candidate) in enumerate(robust_ranked_frontier, start=1)}
        low_order_replay_rank_by_label = {
            candidate.label: index for index, (_, candidate) in enumerate(low_order_replay_ranked_frontier, start=1)
        }
        waiting_frontier.sort(
            key=lambda item: self._official_rerun_bundle_rank_key(
                item[0],
                item[1],
                replay_shortlist_rank=latest_replay_shortlist_ranks.get(item[1].label),
            ),
            reverse=True,
        )
        waiting_frontier = waiting_frontier[:limit]
        selected_labels = {candidate.label for _, candidate in waiting_frontier}
        skipped_requested_missing = [label for label in requested_labels if label not in selected_labels]
        if not waiting_frontier:
            bundle = {
                "bundle_kind": "official_rerun_bundle",
                "candidate_count": 0,
                "baseline_run_ids": list(baseline_run_ids or []),
                "requested_candidate_labels": requested_labels,
                "logs_root": str(logs_root),
                "next_step": (
                    "No wait_official registry candidates. Register kept algorithm variants "
                    "before generating official rerun payloads."
                ),
                "candidates": [],
                "empty_reason": (
                    "no_requested_wait_official_registry_candidates"
                    if requested_labels
                    else "no_wait_official_registry_candidates"
                ),
                "skipped_unregistered_wait_official_labels": self._dedupe(skipped_unregistered),
                "skipped_replay_gate_rejected_labels": self._dedupe(skipped_replay_gate),
                "skipped_official_upload_unsafe_labels": self._dedupe(
                    [str(item.get("label")) for item in skipped_upload_unsafe if item.get("label")]
                ),
                "skipped_official_upload_unsafe_candidates": skipped_upload_unsafe,
                "skipped_requested_candidate_labels": skipped_requested_missing,
                "fast_empty": True,
            }
            bundle["official_bundle_hash"] = sha256_text(
                stable_json(
                    {
                        "bundle_kind": bundle["bundle_kind"],
                        "session_id": session.session_id,
                        "empty_reason": bundle["empty_reason"],
                        "requested_candidate_labels": requested_labels,
                        "skipped_unregistered_wait_official_labels": bundle[
                            "skipped_unregistered_wait_official_labels"
                        ],
                        "skipped_replay_gate_rejected_labels": bundle["skipped_replay_gate_rejected_labels"],
                        "skipped_official_upload_unsafe_labels": bundle[
                            "skipped_official_upload_unsafe_labels"
                        ],
                        "skipped_requested_candidate_labels": bundle["skipped_requested_candidate_labels"],
                    }
                )
            )
            return bundle

        baseline_run_ids = baseline_run_ids or self._numeric_baseline_ids(session)
        waiting: List[Dict[str, Any]] = []
        for bundle_rank, (rank, candidate) in enumerate(waiting_frontier, start=1):
            identity = self._official_candidate_identity(candidate.label, candidate.candidate_path)
            replay_shortlist_rank = latest_replay_shortlist_ranks.get(candidate.label)
            bundle_rank_key = self._official_rerun_bundle_rank_key(
                rank,
                candidate,
                replay_shortlist_rank=replay_shortlist_rank,
            )
            robust_rank_key = self._official_rerun_bundle_robust_rank_key(rank, candidate)
            low_order_replay_rank_key = self._official_rerun_bundle_low_order_replay_rank_key(
                rank,
                candidate,
                replay_shortlist_rank=replay_shortlist_rank,
            )
            waiting.append(
                {
                    "bundle_rank": bundle_rank,
                    "rank": rank,
                    "frontier_rank": rank,
                    "bundle_rank_key": list(bundle_rank_key),
                    "robust_score_rank": robust_rank_by_label.get(candidate.label),
                    "robust_score_rank_key": list(robust_rank_key),
                    "low_order_replay_rank": low_order_replay_rank_by_label.get(candidate.label),
                    "low_order_replay_rank_key": list(low_order_replay_rank_key),
                    "rank_components": self._official_rerun_bundle_rank_components(
                        rank,
                        candidate,
                        replay_shortlist_rank=replay_shortlist_rank,
                    ),
                    "final_shortlist_rank": self._official_feedback_shortlist_rank(candidate.label),
                    "latest_replay_shortlist_rank": replay_shortlist_rank,
                    "candidate_id": candidate.candidate_id,
                    "candidate_label": candidate.label,
                    "candidate_path": candidate.candidate_path,
                    "candidate_code_hash": identity.get("candidate_code_hash"),
                    "candidate_canonical_source_hash": identity.get("candidate_canonical_source_hash"),
                    "candidate_identity_hash": identity.get("candidate_identity_hash"),
                    "official_upload_preflight": official_upload_preflights.get(candidate.label, {}),
                    "estimated_edge": candidate.estimated_edge,
                    "suite_verdict": candidate.suite_verdict,
                    "restore_verdict": candidate.restore_verdict,
                    "promotion_reasons": promotion.get("reasons", []),
                    "promotion_checks": promotion.get("checks", {}),
                    "baseline_equivalent_replay_gate_waiver": baseline_equivalent_replay_waivers.get(candidate.label),
                    "known_risks": candidate.main_risks,
                    "record_official_batch_payload_template": {
                        "session_id": session.session_id,
                        "candidate_label": candidate.label,
                        "run_ids": [],
                        "baseline_run_ids": baseline_run_ids,
                        "logs_root": str(logs_root),
                        "expected_candidate_code_hash": identity.get("candidate_code_hash"),
                        "expected_candidate_canonical_source_hash": identity.get("candidate_canonical_source_hash"),
                        "expected_candidate_identity_hash": identity.get("candidate_identity_hash"),
                        "notes": "Fill run_ids with official frozen rerun ids for this exact candidate.",
                    },
                }
            )
        bundle = {
            "bundle_kind": "official_rerun_bundle",
            "candidate_count": len(waiting),
            "baseline_run_ids": baseline_run_ids,
            "requested_candidate_labels": requested_labels,
            "logs_root": str(logs_root),
            "next_step": "Run official frozen reruns for each candidate, then call record_official_batch or ingest_official_results with run_ids.",
            "candidates": waiting,
            "ranking_kind": "official_rerun_bundle_dual_rank_v2",
            "default_candidate_order": "combined_replay_shortlist_safety_and_robust_score",
            "ranking_views": {
                "robust_score": self._official_rerun_bundle_ranking_view(
                    robust_ranked_frontier,
                    limit=limit,
                    ranker=lambda frontier_rank, candidate: self._official_rerun_bundle_robust_rank_key(
                        frontier_rank,
                        candidate,
                    ),
                ),
                "low_order_replay": self._official_rerun_bundle_ranking_view(
                    low_order_replay_ranked_frontier,
                    limit=limit,
                    ranker=lambda frontier_rank, candidate: self._official_rerun_bundle_low_order_replay_rank_key(
                        frontier_rank,
                        candidate,
                        replay_shortlist_rank=latest_replay_shortlist_ranks.get(candidate.label),
                    ),
                ),
            },
            "skipped_replay_gate_rejected_labels": self._dedupe(skipped_replay_gate),
            "skipped_official_upload_unsafe_labels": self._dedupe(
                [str(item.get("label")) for item in skipped_upload_unsafe if item.get("label")]
            ),
            "skipped_official_upload_unsafe_candidates": skipped_upload_unsafe,
            "skipped_requested_candidate_labels": skipped_requested_missing,
            "baseline_equivalent_replay_gate_waivers": baseline_equivalent_replay_waivers,
        }
        bundle_hash = sha256_text(
            stable_json(
                {
                    "bundle_kind": bundle["bundle_kind"],
                    "session_id": session.session_id,
                    "baseline_run_ids": baseline_run_ids,
                    "requested_candidate_labels": requested_labels,
                    "logs_root": str(logs_root),
                    "candidates": [
                        {
                            "candidate_label": item.get("candidate_label"),
                            "candidate_code_hash": item.get("candidate_code_hash"),
                            "candidate_canonical_source_hash": item.get("candidate_canonical_source_hash"),
                            "candidate_identity_hash": item.get("candidate_identity_hash"),
                        }
                        for item in waiting
                    ],
                }
            )
        )
        bundle["official_bundle_hash"] = bundle_hash
        for item in waiting:
            item["official_bundle_hash"] = bundle_hash
            item["record_official_batch_payload_template"]["official_bundle_hash"] = bundle_hash
        if persist:
            artifact_path = self.store.artifact_dir(session.session_id) / f"official_rerun_bundle_top_{len(waiting)}.json"
            artifact_path.write_text(json.dumps(bundle, indent=2, sort_keys=True))
            bundle["artifact_path"] = str(artifact_path)
        return bundle

    def _latest_completed_replay_shortlist_ranks(self, session: SessionState) -> Dict[str, int]:
        snapshots: List[Dict[str, Any]] = []
        for snapshot_key in (
            "round5_replay_candidates",
            "round4_replay_candidates",
            "round3_replay_candidates",
        ):
            snapshot = session.evidence_snapshots.get(snapshot_key, {})
            if isinstance(snapshot, dict) and str(snapshot.get("status") or "") == "completed":
                snapshots.append({**snapshot, "_snapshot_key": snapshot_key})
        if not snapshots:
            return {}
        snapshots.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("generated_at") or ""),
                str(item.get("artifact_path") or ""),
            )
        )
        snapshot = snapshots[-1]
        labels: List[str] = []
        artifact_path_raw = snapshot.get("artifact_path")
        if artifact_path_raw:
            artifact_path = Path(str(artifact_path_raw))
            if artifact_path.exists() and artifact_path.is_file():
                try:
                    report = self.store.read_json_with_retry(artifact_path)
                except (json.JSONDecodeError, OSError):
                    report = {}
                reports = report.get("candidate_reports", []) if isinstance(report, dict) else []
                if isinstance(reports, list) and reports:
                    sorted_reports = sorted(
                        [item for item in reports if isinstance(item, dict)],
                        key=self._replay_candidate_sort_key,
                        reverse=True,
                    )
                    labels.extend(str(item.get("candidate_label") or "") for item in sorted_reports)
        best_candidate = snapshot.get("best_candidate", {}) if isinstance(snapshot.get("best_candidate"), dict) else {}
        if best_candidate.get("candidate_label"):
            labels.insert(0, str(best_candidate.get("candidate_label")))
        completed_labels = snapshot.get("completed_candidate_labels", [])
        if isinstance(completed_labels, list):
            labels.extend(str(label) for label in completed_labels if label)
        return {label: index for index, label in enumerate(self._dedupe([label for label in labels if label]), start=1)}

    def _official_rerun_bundle_rank_components(
        self,
        frontier_rank: int,
        candidate: CandidateRecord,
        *,
        replay_shortlist_rank: Optional[int] = None,
    ) -> Dict[str, Any]:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        algorithm_metrics = metadata.get("algorithm_metrics", {}) if isinstance(metadata.get("algorithm_metrics"), dict) else {}
        tie = algorithm_metrics.get("tie_breaker", {}) if isinstance(algorithm_metrics.get("tie_breaker"), dict) else {}
        promotion = metadata.get("promotion", {}) if isinstance(metadata.get("promotion"), dict) else {}
        reasons = {str(reason) for reason in promotion.get("reasons", [])} if isinstance(promotion.get("reasons"), list) else set()
        official = metadata.get("official", {}) if isinstance(metadata.get("official"), dict) else {}
        return {
            "frontier_rank": frontier_rank,
            "final_shortlist_rank": self._official_feedback_shortlist_rank(candidate.label),
            "latest_replay_shortlist_rank": replay_shortlist_rank,
            "safer_equivalent_fewer_orders": "safer_equivalent_fewer_orders" in reasons,
            "official_delta": self._optional_float(official.get("median_profit_delta_vs_baseline")),
            "robust_score": self._optional_float(algorithm_metrics.get("robust_score")),
            "improvement_vs_baseline": self._optional_float(algorithm_metrics.get("improvement_vs_baseline")),
            "holdout_final_total_pnl": self._optional_float(algorithm_metrics.get("holdout_final_total_pnl")),
            "submitted_order_count": self._optional_float(tie.get("submitted_order_count")),
            "max_product_drawdown": self._optional_float(tie.get("max_product_drawdown")),
            "official_fill_likelihood": self._optional_float(tie.get("official_fill_likelihood")),
        }

    def _official_rerun_bundle_ranking_view(
        self,
        ranked_frontier: List[tuple[int, CandidateRecord]],
        *,
        limit: int,
        ranker: Any,
    ) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for view_rank, (frontier_rank, candidate) in enumerate(ranked_frontier[: max(1, limit)], start=1):
            metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
            algorithm_metrics = metadata.get("algorithm_metrics", {}) if isinstance(metadata.get("algorithm_metrics"), dict) else {}
            tie = algorithm_metrics.get("tie_breaker", {}) if isinstance(algorithm_metrics.get("tie_breaker"), dict) else {}
            rows.append(
                {
                    "view_rank": view_rank,
                    "frontier_rank": frontier_rank,
                    "candidate_label": candidate.label,
                    "rank_key": list(ranker(frontier_rank, candidate)),
                    "robust_score": algorithm_metrics.get("robust_score"),
                    "improvement_vs_baseline": algorithm_metrics.get("improvement_vs_baseline"),
                    "holdout_final_total_pnl": algorithm_metrics.get("holdout_final_total_pnl"),
                    "submitted_order_count": tie.get("submitted_order_count"),
                    "max_product_drawdown": tie.get("max_product_drawdown"),
                    "estimated_edge": candidate.estimated_edge,
                }
            )
        return rows

    def _official_rerun_bundle_robust_rank_key(
        self,
        frontier_rank: int,
        candidate: CandidateRecord,
    ) -> tuple:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        algorithm_metrics = metadata.get("algorithm_metrics", {}) if isinstance(metadata.get("algorithm_metrics"), dict) else {}
        official = metadata.get("official", {}) if isinstance(metadata.get("official"), dict) else {}
        robust_score = self._optional_float(algorithm_metrics.get("robust_score"))
        improvement = self._optional_float(algorithm_metrics.get("improvement_vs_baseline"))
        holdout = self._optional_float(algorithm_metrics.get("holdout_final_total_pnl"))
        official_delta = self._optional_float(official.get("median_profit_delta_vs_baseline"))
        return (
            float(robust_score if robust_score is not None else candidate.estimated_edge or -1_000_000.0),
            float(improvement if improvement is not None else -1_000_000.0),
            float(holdout if holdout is not None else -1_000_000.0),
            float(official_delta if official_delta is not None else -1_000_000.0),
            -int(frontier_rank),
        )

    def _official_rerun_bundle_low_order_replay_rank_key(
        self,
        frontier_rank: int,
        candidate: CandidateRecord,
        *,
        replay_shortlist_rank: Optional[int] = None,
    ) -> tuple:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        algorithm_metrics = metadata.get("algorithm_metrics", {}) if isinstance(metadata.get("algorithm_metrics"), dict) else {}
        tie = algorithm_metrics.get("tie_breaker", {}) if isinstance(algorithm_metrics.get("tie_breaker"), dict) else {}
        promotion = metadata.get("promotion", {}) if isinstance(metadata.get("promotion"), dict) else {}
        reasons = {str(reason) for reason in promotion.get("reasons", [])} if isinstance(promotion.get("reasons"), list) else set()
        robust_score = self._optional_float(algorithm_metrics.get("robust_score"))
        order_count = self._optional_float(tie.get("submitted_order_count"))
        product_drawdown = self._optional_float(tie.get("max_product_drawdown"))
        fill_likelihood = self._optional_float(tie.get("official_fill_likelihood"))
        replay_shortlist_score = 500.0 - float(replay_shortlist_rank) if replay_shortlist_rank is not None else 0.0
        return (
            replay_shortlist_score,
            1 if "safer_equivalent_fewer_orders" in reasons else 0,
            -float(order_count if order_count is not None else 1_000_000.0),
            -float(product_drawdown if product_drawdown is not None else 1_000_000.0),
            float(fill_likelihood if fill_likelihood is not None else 0.0),
            float(robust_score if robust_score is not None else candidate.estimated_edge or -1_000_000.0),
            -int(frontier_rank),
        )

    def _official_rerun_bundle_rank_key(
        self,
        frontier_rank: int,
        candidate: CandidateRecord,
        *,
        replay_shortlist_rank: Optional[int] = None,
    ) -> tuple:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        algorithm_metrics = metadata.get("algorithm_metrics", {}) if isinstance(metadata.get("algorithm_metrics"), dict) else {}
        tie = algorithm_metrics.get("tie_breaker", {}) if isinstance(algorithm_metrics.get("tie_breaker"), dict) else {}
        promotion = metadata.get("promotion", {}) if isinstance(metadata.get("promotion"), dict) else {}
        reasons = {str(reason) for reason in promotion.get("reasons", [])} if isinstance(promotion.get("reasons"), list) else set()
        robust_score = self._optional_float(algorithm_metrics.get("robust_score"))
        improvement = self._optional_float(algorithm_metrics.get("improvement_vs_baseline"))
        holdout = self._optional_float(algorithm_metrics.get("holdout_final_total_pnl"))
        order_count = self._optional_float(tie.get("submitted_order_count"))
        product_drawdown = self._optional_float(tie.get("max_product_drawdown"))
        fill_likelihood = self._optional_float(tie.get("official_fill_likelihood"))
        shortlist_rank = self._official_feedback_shortlist_rank(candidate.label)
        shortlist_score = 1000.0 - float(shortlist_rank) if shortlist_rank is not None else 0.0
        replay_shortlist_score = 500.0 - float(replay_shortlist_rank) if replay_shortlist_rank is not None else 0.0
        official = metadata.get("official", {}) if isinstance(metadata.get("official"), dict) else {}
        official_delta = self._optional_float(official.get("median_profit_delta_vs_baseline"))
        return (
            shortlist_score,
            replay_shortlist_score,
            1 if "safer_equivalent_fewer_orders" in reasons else 0,
            float(official_delta if official_delta is not None else -1_000_000.0),
            float(robust_score if robust_score is not None else candidate.estimated_edge or -1_000_000.0),
            float(improvement if improvement is not None else -1_000_000.0),
            float(holdout if holdout is not None else -1_000_000.0),
            -float(order_count if order_count is not None else 1_000_000.0),
            -float(product_drawdown if product_drawdown is not None else 1_000_000.0),
            float(fill_likelihood if fill_likelihood is not None else 0.0),
            -int(frontier_rank),
        )

    def _official_feedback_shortlist_rank(self, label: str) -> Optional[int]:
        text = str(label)
        if text == "algo_exp_c5c1db382d_v5100_entry_after50_registered_cap1_b7":
            return 1
        if text == "algo_exp_69c8d6ab82_v5100_spread4_chain30_no_late73_cap1_b4":
            return 2
        if text in {
            "algo_exp_69c8d6ab82_v5100_spread4_no_late70_cap1_b4",
            "algo_exp_69c8d6ab82_v5100_spread4_no_late71_cap1_b4",
            "algo_exp_69c8d6ab82_v5100_spread4_no_late72_cap1_b4",
            "algo_exp_69c8d6ab82_v5100_spread4_no_late725_cap1_b4",
        }:
            return 3
        if text == "algo_exp_a81b54d8c9_v5100_spread4_fastcover_cap1_b2":
            return 4
        if text == "algo_exp_8a51036dc5_v5100_spread4_bestbid_buy_cap1_b3":
            return 5
        return None

    def _promotion_hit_rate_dashboard(
        self,
        session: SessionState,
        limit: int = 20,
        mode: str = "cumulative_label",
        include_campaigns: bool = True,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        requested_mode = str(mode or "cumulative_label")
        normalized_mode = "cumulative_label" if requested_mode in {"event", "cumulative_label"} else requested_mode
        if normalized_mode not in {"cumulative_label", "unique_label"}:
            normalized_mode = "cumulative_label"
        history = history_data or self.history_store.load()
        candidates = [row for row in history.get("candidates", {}).values() if isinstance(row, dict)]
        groups: Dict[str, Dict[str, Dict[str, Any]]] = {"product_family": {}, "motif": {}}

        def ensure(bucket: str, key: str) -> Dict[str, Any]:
            return groups[bucket].setdefault(
                key,
                {
                    "key": key,
                    "unique_label_count": 0,
                    "seen_count": 0,
                    "local_pass_count": 0,
                    "local_reject_count": 0,
                    "round_portable_count": 0,
                    "round_reject_count": 0,
                    "wait_official_count": 0,
                    "promote_count": 0,
                    "official_positive_count": 0,
                    "official_negative_count": 0,
                    "best_estimated_edge": None,
                    "labels": [],
                },
            )

        for row in candidates:
            family = str(row.get("product_family") or "mixed")
            motif = str(row.get("recipe") or row.get("kind") or "candidate")
            for bucket, key in (("product_family", family), ("motif", motif)):
                target = ensure(bucket, key)
                target["unique_label_count"] += 1
                if normalized_mode == "unique_label":
                    target["seen_count"] += 1 if int(row.get("seen_count", 0) or 0) > 0 else 0
                    for count_key in (
                        "local_pass_count",
                        "local_reject_count",
                        "round_portable_count",
                        "round_reject_count",
                        "official_positive_count",
                        "official_negative_count",
                    ):
                        target[count_key] += 1 if int(row.get(count_key, 0) or 0) > 0 else 0
                else:
                    target["seen_count"] += int(row.get("seen_count", 0) or 0)
                    for count_key in (
                        "local_pass_count",
                        "local_reject_count",
                        "round_portable_count",
                        "round_reject_count",
                        "official_positive_count",
                        "official_negative_count",
                    ):
                        target[count_key] += int(row.get(count_key, 0) or 0)
                decision = row.get("latest_promotion_decision")
                if decision == "wait_official":
                    target["wait_official_count"] += 1
                elif decision == "promote":
                    target["promote_count"] += 1
                edge = row.get("best_estimated_edge")
                if edge is not None:
                    target["best_estimated_edge"] = (
                        float(edge)
                        if target["best_estimated_edge"] is None
                        else max(float(target["best_estimated_edge"]), float(edge))
                    )
                if len(target["labels"]) < 8 and row.get("label"):
                    target["labels"].append(str(row.get("label")))

        def finish(rows: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
            finished: List[Dict[str, Any]] = []
            for row in rows.values():
                portable_trials = row["round_portable_count"] + row["round_reject_count"]
                official_trials = row["official_positive_count"] + row["official_negative_count"]
                local_trials = row["local_pass_count"] + row["local_reject_count"]
                row["portable_upgrade_rate"] = round(row["round_portable_count"] / portable_trials, 4) if portable_trials else None
                row["official_positive_rate"] = round(row["official_positive_count"] / official_trials, 4) if official_trials else None
                row["local_pass_rate"] = round(row["local_pass_count"] / local_trials, 4) if local_trials else None
                row["event_based_counts"] = False
                row["count_mode"] = normalized_mode
                row["count_grain"] = "aggregate_candidate_history" if normalized_mode == "cumulative_label" else "unique_candidate_label"
                row["latest_decision_count_grain"] = "latest_candidate_label_decision"
                finished.append(row)
            finished.sort(
                key=lambda item: (
                    item.get("official_positive_rate") if item.get("official_positive_rate") is not None else -1.0,
                    item.get("portable_upgrade_rate") if item.get("portable_upgrade_rate") is not None else -1.0,
                    int(item.get("wait_official_count", 0)),
                    int(item.get("unique_label_count", 0)),
                ),
                reverse=True,
            )
            return finished[:limit]

        current_waiting = [
            candidate.label
            for candidate in session.candidate_frontier
            if candidate.metadata.get("promotion", {}).get("decision") == "wait_official"
        ]
        dashboard = {
            "dashboard_kind": "promotion_hit_rate",
            "requested_count_mode": requested_mode,
            "count_mode": normalized_mode,
            "count_grain": "aggregate_candidate_history" if normalized_mode == "cumulative_label" else "unique_candidate_label",
            "event_based_counts": False,
            "event_mode_alias_for": "cumulative_label" if requested_mode == "event" else None,
            "unique_label_counts": normalized_mode == "unique_label",
            "current_wait_official_labels": current_waiting,
            "product_family": finish(groups["product_family"]),
            "motif": finish(groups["motif"]),
        }
        if include_campaigns:
            dashboard["next_alpha_campaigns"] = self._next_alpha_campaigns(session, history_data=history)
        return dashboard

    def _latest_synthesized_batch(self, session: SessionState) -> Dict[str, Any]:
        for batch in reversed(session.generated_batches):
            batch_id = str(batch.get("batch_id", ""))
            if not batch_id.startswith((
                "synth_",
                "auto_synth_",
                "round3_synth_",
                "round3_around_",
                "round3_ablate_",
                "round4_synth_",
                "round4_around_",
                "round4_ablate_",
                "round5_synth_",
                "round5_around_",
                "round5_ablate_",
            )):
                continue
            return batch
        return {}

    def _latest_synthesized_batch_labels(self, session: SessionState, include_all: bool = False) -> List[str]:
        batch = self._latest_synthesized_batch(session)
        if batch:
            blocked_labels = set(str(label) for label in batch.get("preflight_blocked_candidate_labels", []) if label)
            if include_all:
                candidate_labels = [
                    str(label)
                    for label in batch.get("candidate_labels", [])
                    if label and str(label) not in blocked_labels
                ]
                if candidate_labels:
                    return candidate_labels
            candidate_labels = [
                str(label)
                for label in batch.get("eligible_candidate_labels", [])
                if label and str(label) not in blocked_labels
            ]
            if not candidate_labels:
                candidate_labels = [
                    str(label)
                    for label in batch.get("review_candidate_labels", [])
                    if label and str(label) not in blocked_labels
                ]
            if not candidate_labels and "motif_activation_panel" not in batch:
                candidate_labels = [
                    str(label)
                    for label in batch.get("candidate_labels", [])
                    if label and str(label) not in blocked_labels
                ]
            if candidate_labels:
                return candidate_labels
        return []

    def _evaluate_latest_synthesized_only(self, session: SessionState, payload: Dict[str, Any]) -> bool:
        value = payload.get("evaluate_latest_synthesized_only")
        if value is None:
            value = session.constraints.get("evaluate_latest_synthesized_only")
        return bool(value)

    def _resolve_candidate_label_inputs(self, raw_value: Any) -> List[str]:
        if raw_value in (None, ""):
            return []
        if isinstance(raw_value, (str, Path)):
            raw_items = [str(raw_value)]
        else:
            raw_items = [str(item) for item in list(raw_value) if item]
        labels: List[str] = []
        for item in raw_items:
            token = str(item).strip()
            if not token:
                continue
            if token.startswith("@"):
                token = token[1:].strip()
            path = Path(token)
            if not path.is_absolute():
                path = ROOT / path
            if path.exists() and path.is_file():
                labels.extend(self._labels_from_artifact_path(path))
            else:
                labels.append(str(item).strip())
        return self._dedupe(labels)

    def _labels_from_artifact_path(self, path: Path) -> List[str]:
        if path.suffix.lower() == ".json":
            data = json.loads(path.read_text())
            return self._labels_from_artifact_payload(data)
        labels: List[str] = []
        for line in path.read_text().splitlines():
            for token in line.replace(",", " ").split():
                value = token.strip()
                if value:
                    labels.append(value)
        return self._dedupe(labels)

    def _labels_from_artifact_payload(self, payload: Any) -> List[str]:
        labels: List[str] = []

        def add(value: Any) -> None:
            if isinstance(value, str) and value.strip():
                labels.append(value.strip())

        def add_many(values: Any) -> None:
            if isinstance(values, list):
                for value in values:
                    if isinstance(value, dict):
                        add(value.get("label"))
                    else:
                        add(value)

        if isinstance(payload, list):
            add_many(payload)
        elif isinstance(payload, dict):
            for key in (
                "candidate_labels",
                "labels",
                "selected_candidates",
                "tested_unique_labels",
                "generated_unique_labels",
            ):
                add_many(payload.get(key))
            metadata = payload.get("metadata", {})
            if isinstance(metadata, dict):
                for key in ("candidate_labels", "selected_candidates", "labels"):
                    add_many(metadata.get(key))
            for key in ("candidate_reports", "ranked_candidates", "candidates", "proposals", "variants"):
                value = payload.get(key)
                if isinstance(value, dict):
                    add_many([{"label": label} for label in value.keys()])
                else:
                    add_many(value)
            for key in ("latest_generated_batch", "batch", "candidate_selection_plan"):
                nested = payload.get(key)
                if isinstance(nested, dict):
                    labels.extend(self._labels_from_artifact_payload(nested))
        return self._dedupe(labels)

    def _candidate_selection_composition(self, session: SessionState, candidate_labels: List[str]) -> Dict[str, Any]:
        labels = self._dedupe([str(label) for label in candidate_labels if label])
        latest_batch = self._latest_synthesized_batch(session)
        latest_labels = set(str(label) for label in latest_batch.get("candidate_labels", []) if label)
        generated_labels = {
            str(label)
            for batch in session.generated_batches
            for label in batch.get("candidate_labels", [])
            if label
        }
        metrics = session.evidence_snapshots.get("session_metrics", {})
        previously_tested = set()
        if isinstance(metrics, dict):
            previously_tested.update(str(label) for label in metrics.get("all_sources_tested_unique_labels", []) if label)
        existing_registry_labels = set(self.candidate_registry)
        latest_count = sum(1 for label in labels if label in latest_labels)
        generated_count = sum(1 for label in labels if label in generated_labels)
        previously_tested_count = sum(1 for label in labels if label in previously_tested)
        signatures = self._candidate_eval_signatures(labels)
        clusters = [str(item.get("clone_cluster_id") or "") for item in signatures if item.get("clone_cluster_id")]
        semantics = [str(item.get("semantic_fingerprint") or "") for item in signatures if item.get("semantic_fingerprint")]
        return {
            "candidate_count": len(labels),
            "latest_synthesized_batch_id": latest_batch.get("batch_id"),
            "latest_synthesized_total_count": len(latest_labels),
            "latest_synthesized_count": latest_count,
            "session_generated_count": generated_count,
            "old_or_preexisting_count": len(labels) - latest_count,
            "never_seen_in_session_generation_count": len(labels) - generated_count,
            "previously_tested_count": previously_tested_count,
            "fresh_to_session_metrics_count": len(labels) - previously_tested_count,
            "known_registry_count": sum(1 for label in labels if label in existing_registry_labels),
            "unknown_registry_count": sum(1 for label in labels if label not in existing_registry_labels),
            "semantic_cluster_coverage": {
                "distinct_clone_cluster_count": len(set(clusters)),
                "distinct_semantic_fingerprint_count": len(set(semantics)),
                "missing_clone_cluster_count": len(labels) - len(clusters),
                "cluster_ids": sorted(set(clusters))[:25],
            },
        }

    def _average_seconds_per_completed_report(self, session: SessionState, artifact_type: str, default: float) -> float:
        metrics = session.evidence_snapshots.get("session_metrics", {})
        runs = metrics.get("loop_runs", []) if isinstance(metrics, dict) else []
        samples: List[float] = []
        for run in runs:
            if not isinstance(run, dict) or run.get("artifact_type") != artifact_type:
                continue
            completed = int(run.get("completed_report_count", run.get("completed", 0)) or 0)
            if completed <= 0:
                continue
            artifact_path = None
            for experiment in session.experiments:
                if experiment.experiment_id == run.get("experiment_id"):
                    artifact_path = self._artifact_path_for_experiment(experiment)
                    break
            if artifact_path is None or not artifact_path.exists():
                continue
            try:
                artifact = json.loads(artifact_path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            elapsed = float(artifact.get("metadata", {}).get("elapsed_seconds", 0.0) or 0.0)
            if elapsed > 0.0:
                samples.append(elapsed / completed)
        if samples:
            return max(1.0, sum(samples[-3:]) / len(samples[-3:]))
        return default

    def _evaluation_budget_plan(
        self,
        session: SessionState,
        candidate_labels: List[str],
        *,
        run_round_aware: bool,
        run_idea_library: bool,
    ) -> Dict[str, Any]:
        label_count = len(self._dedupe([str(label) for label in candidate_labels if label]))
        round_seconds_per_report = self._average_seconds_per_completed_report(session, "round_aware", 45.0)
        idea_seconds_per_report = self._average_seconds_per_completed_report(session, "idea_library", 180.0)
        round_budget = self._round_aware_budget_seconds(session) if run_round_aware else 0.0
        idea_budget = 0.0
        if run_idea_library:
            if session.constraints.get("max_runtime_ms"):
                idea_budget = max(30.0, float(session.constraints["max_runtime_ms"]) / 1000.0)
            else:
                idea_budget = 900.0
        round_estimate = (
            min(label_count, max(0, int(round_budget // max(round_seconds_per_report, 1.0))))
            if run_round_aware
            else 0
        )
        shortlist_limit = max(1, min(session.max_candidates_per_batch, max(2, (label_count + 1) // 2)))
        idea_selected = min(label_count if not run_round_aware else shortlist_limit, session.max_candidates_per_batch)
        idea_estimate = (
            min(idea_selected, max(0, int(idea_budget // max(idea_seconds_per_report, 1.0))))
            if run_idea_library
            else 0
        )
        return {
            "candidate_count": label_count,
            "round_aware": {
                "enabled": bool(run_round_aware),
                "selected_tested_count": label_count if run_round_aware else 0,
                "budget_seconds": round_budget,
                "estimated_seconds_per_completed_report": round(round_seconds_per_report, 3),
                "estimated_completed_report_count": round_estimate,
                "estimated_aborted_for_budget_count": max(0, label_count - round_estimate) if run_round_aware else 0,
            },
            "idea_library": {
                "enabled": bool(run_idea_library),
                "selected_tested_count": idea_selected if run_idea_library else 0,
                "budget_seconds": idea_budget,
                "estimated_seconds_per_completed_report": round(idea_seconds_per_report, 3),
                "estimated_completed_report_count": idea_estimate,
                "estimated_aborted_for_budget_count": max(0, idea_selected - idea_estimate) if run_idea_library else 0,
            },
            "expected_selected_tested_count": (label_count if run_round_aware else 0) + (idea_selected if run_idea_library else 0),
            "expected_completed_report_count": round_estimate + idea_estimate,
        }

    def _next_action_from_promotion(self, session: SessionState) -> str:
        decisions = [
            candidate.metadata.get("promotion", {}).get("decision")
            for candidate in session.candidate_frontier
            if self._candidate_replay_disqualification(session, candidate.label) is None
        ]
        if any(decision in {"promote", "baseline_reference"} for decision in decisions):
            return "request_patch_plan"
        if any(decision == "wait_official" for decision in decisions):
            return "record_official_batch"
        return "continue_session"

    def _maybe_auto_synthesize(self, session: SessionState, payload: Dict[str, Any]) -> str:
        auto_synthesize = payload.get("auto_synthesize")
        if auto_synthesize is None:
            auto_synthesize = session.constraints.get("auto_synthesize")
        if auto_synthesize is None:
            auto_synthesize = session.session_role != "evaluation"
        if not auto_synthesize:
            return ""
        if self._is_round3_session(session) or self._is_round4_session(session):
            round_name = self._dataset_scope_round(session) or "ROUND_3"
            max_variants = int(
                payload.get("synthesis_max_variants")
                or session.constraints.get("synthesis_max_variants")
                or max(2, min(6, session.max_candidates_per_batch))
            )
            mode = str(payload.get("synthesis_mode") or session.constraints.get("synthesis_mode") or "auto")
            synthesis = self._synthesize_round3_candidates(
                session,
                payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="auto_synthesis",
                batch_prefix="round4_synth" if round_name == "ROUND_4" else "round3_synth",
                source="round4_auto_synth" if round_name == "ROUND_4" else "auto_synth",
                round_name=round_name,
            )
            return (
                f"{round_name.replace('_', ' ')} auto-synthesized {len(synthesis['variants'])} candidate variants "
                f"from {', '.join(synthesis['parent_labels'])}."
            )
        if self._is_round5_session(session):
            max_variants = int(
                payload.get("synthesis_max_variants")
                or session.constraints.get("synthesis_max_variants")
                or max(2, min(6, session.max_candidates_per_batch))
            )
            mode = str(payload.get("synthesis_mode") or session.constraints.get("synthesis_mode") or "auto")
            synthesis = self._synthesize_round5_candidates(
                session,
                payload,
                max_variants=max_variants,
                mode=mode,
                snapshot_key="auto_synthesis",
                batch_prefix="round5_synth",
                source="round5_auto_synth",
            )
            return (
                f"ROUND 5 auto-synthesized {len(synthesis['variants'])} current-algorithm variants "
                f"from {', '.join(synthesis['parent_labels'])}."
            )

        max_variants = int(
            payload.get("synthesis_max_variants")
            or session.constraints.get("synthesis_max_variants")
            or max(2, min(6, session.max_candidates_per_batch))
        )
        mode = str(payload.get("synthesis_mode") or session.constraints.get("synthesis_mode") or "auto")
        parents = self._preferred_parent_labels(session, mode, max_variants=max_variants)
        pre_synthesis_forecast = self._pre_synthesis_coverage_forecast(
            session,
            parents,
            mode=mode,
            max_variants=max_variants,
        )
        recipe_budget_controls = self._synthesis_recipe_budget_controls(
            session,
            payload,
            max_variants=max_variants,
        )
        variants = synthesize_variants(
            parents,
            max_variants=max_variants,
            mode=mode,
            recipe_budget_controls=recipe_budget_controls,
            registry=self.candidate_registry,
        )
        self.candidate_registry = load_candidate_registry()
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        session.evidence_snapshots["auto_synthesis"] = {
            "parent_labels": parents,
            "variant_count": len(variants),
            "mode": mode,
            "variants": variants,
            "recipe_budget_controls": recipe_budget_controls,
            "next_alpha_campaigns": self._next_alpha_campaigns(session),
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
        }
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"auto_synth_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": self._session_focus_family(session),
                    "candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                }
            )
            batch_index = len(session.generated_batches) - 1
            preflight_summary = self._apply_candidate_preflight_to_generated_batch(
                session,
                batch_index,
                source_context="auto_synth",
            )
            session.evidence_snapshots["auto_synthesis"]["candidate_preflight"] = preflight_summary
            panel_summary = self._apply_motif_panel_to_generated_batch(
                session,
                variants,
                batch_index,
                source="auto_synth",
            )
            return f"Auto-synthesized {len(variants)} candidate variants. {panel_summary}".strip()
        return "Auto-synthesis ran but found no new candidate variants."

    def _round3_should_auto_synthesize(self, session: SessionState, payload: Dict[str, Any]) -> bool:
        auto_synthesize = payload.get("auto_synthesize")
        if auto_synthesize is None:
            auto_synthesize = session.constraints.get("auto_synthesize")
        if auto_synthesize is None:
            auto_synthesize = session.session_role != "evaluation"
        return bool(auto_synthesize)

    def _round3_synthesis_exclude_labels(self, session: SessionState, payload: Dict[str, Any]) -> set[str]:
        labels: set[str] = {str(label) for label in (payload.get("exclude_labels") or []) if label}
        for batch in session.generated_batches:
            labels.update(str(label) for label in batch.get("candidate_labels", []) if label)
            labels.update(str(label) for label in batch.get("eligible_candidate_labels", []) if label)
            for proposal in batch.get("proposals", []):
                if isinstance(proposal, dict) and proposal.get("label"):
                    labels.add(str(proposal["label"]))
        for snapshot_key in ("auto_synthesis", "synthesized_candidates", "generate_around_candidate", "ablate_candidate"):
            snapshot = session.evidence_snapshots.get(snapshot_key, {})
            if not isinstance(snapshot, dict):
                continue
            labels.update(str(label) for label in snapshot.get("candidate_labels", []) if label)
            for variant in snapshot.get("variants", []):
                if isinstance(variant, dict) and variant.get("label"):
                    labels.add(str(variant["label"]))
        expanded = set(labels)
        for label in labels:
            if label.startswith("round3_"):
                expanded.add(f"round4_{label[len('round3_'):]}")
            elif label.startswith("round4_"):
                expanded.add(f"round3_{label[len('round4_'):]}")
        return expanded

    def _resolve_round_synthesis_anchor_label(self, session: SessionState, payload: Dict[str, Any]) -> str:
        raw_label = str(payload.get("candidate_label") or "").strip()
        candidate = self._resolve_candidate(session, payload.get("candidate_id"), raw_label)
        anchor_label = candidate.label if candidate is not None else raw_label
        if not anchor_label:
            return "anchor_reference"
        self._refresh_candidate_registry_for_session(session)
        if anchor_label not in self.candidate_registry:
            raise ValueError(f"Unknown candidate anchor label: {anchor_label}")
        return anchor_label

    def _ablation_wall_clock_guard(self, session: SessionState, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw_budget = (
            payload.get("timeout_seconds")
            or payload.get("max_runtime_seconds")
            or (payload.get("recipe_budget_controls") or {}).get("wall_clock_budget_seconds")
        )
        budget_seconds = float(raw_budget) if raw_budget is not None else min(300.0, self._command_timeout(session))
        if budget_seconds <= 0:
            raise ValueError("ablate_candidate timeout_seconds must be positive")
        started_monotonic = time.monotonic()
        return {
            "enabled": True,
            "budget_seconds": budget_seconds,
            "started_at": utc_now_iso(),
            "_started_monotonic": started_monotonic,
            "_deadline_monotonic": started_monotonic + budget_seconds,
        }

    def _synthesis_wall_clock_status(self, guard: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if not guard:
            return {"enabled": False}
        now = time.monotonic()
        started = float(guard.get("_started_monotonic") or now)
        deadline = float(guard.get("_deadline_monotonic") or now)
        elapsed = max(0.0, now - started)
        remaining = max(0.0, deadline - now)
        timed_out = remaining <= 0.0
        return {
            "enabled": True,
            "budget_seconds": float(guard.get("budget_seconds") or 0.0),
            "elapsed_seconds": round(elapsed, 6),
            "remaining_seconds": round(remaining, 6),
            "started_at": guard.get("started_at"),
            "timed_out": timed_out,
            "stopped_for_budget_guard": timed_out,
            "stopped_reason": "synthesis_wall_clock_budget_exhausted" if timed_out else None,
        }

    def _synthesize_round3_candidates(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        max_variants: int,
        mode: str,
        snapshot_key: str,
        batch_prefix: str,
        source: str,
        round_name: str = "ROUND_3",
    ) -> Dict[str, Any]:
        requested_parents = list(payload.get("parent_labels") or [])
        allowed_parent_families = {"round3", "round4"} if round_name == "ROUND_4" else {"round3"}
        parents = default_round3_parent_labels(
            [str(label) for label in requested_parents],
            fallback_limit=max(2, min(4, max_variants)),
            registry=self.candidate_registry,
            allowed_parent_families=allowed_parent_families,
        )
        guard = payload.get("_synthesis_wall_clock_guard")
        deadline = payload.get("_synthesis_deadline_monotonic")
        pre_synthesis_forecast = self._round3_pre_synthesis_coverage_forecast(
            parents,
            mode=mode,
            max_variants=max_variants,
        )
        recipe_budget_controls = self._synthesis_recipe_budget_controls(
            session,
            payload,
            max_variants=max_variants,
        )
        excluded_prior_labels = self._round3_synthesis_exclude_labels(session, payload)
        wall_clock_before = self._synthesis_wall_clock_status(guard if isinstance(guard, dict) else None)
        variants = synthesize_round3_variants(
            parents,
            max_variants=max_variants,
            mode=mode,
            recipe_budget_controls=recipe_budget_controls,
            registry=self.candidate_registry,
            exclude_labels=excluded_prior_labels,
            allowed_parent_families=allowed_parent_families,
            deadline_monotonic=float(deadline) if deadline is not None else None,
        )
        wall_clock_after_synthesis = self._synthesis_wall_clock_status(guard if isinstance(guard, dict) else None)
        skip_post_processing = bool(wall_clock_after_synthesis.get("timed_out"))
        if round_name == "ROUND_4":
            variants = self._retag_round4_generated_variants(variants)
        if not skip_post_processing:
            self.candidate_registry = load_candidate_registry()
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        snapshot = {
            "round": round_name,
            "parent_labels": parents,
            "variant_count": len(variants),
            "mode": mode,
            "variants": variants,
            "recipe_budget_controls": recipe_budget_controls,
            "excluded_prior_label_count": len(excluded_prior_labels),
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
            "generator_expansion": payload.get("generator_expansion"),
            "legacy_pepper_osmium_synthesis_disabled": True,
            "round3_product_surface_reused": round_name == "ROUND_4",
            "counterparty_identity_required": round_name == "ROUND_4",
            "allowed_parent_families": sorted(allowed_parent_families),
            "wall_clock_guard": {
                **wall_clock_after_synthesis,
                "before_synthesis": wall_clock_before,
                "skipped_post_processing_for_budget": skip_post_processing,
                "completed_variant_count": len(variants),
            },
        }
        session.evidence_snapshots[snapshot_key] = snapshot
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"{batch_prefix}_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": "round4" if round_name == "ROUND_4" else "round3",
                    "candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "source": source,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                    "generator_expansion": payload.get("generator_expansion"),
                    "wall_clock_guard": snapshot["wall_clock_guard"],
                }
            )
            if skip_post_processing:
                snapshot["candidate_preflight"] = {
                    "status": "skipped",
                    "reason": "synthesis_wall_clock_budget_exhausted",
                    "candidate_count": len(variants),
                    "pass_count": 0,
                    "fail_count": 0,
                }
            else:
                snapshot["candidate_preflight"] = self._apply_candidate_preflight_to_generated_batch(
                    session,
                    len(session.generated_batches) - 1,
                    source_context=source,
                )
        return snapshot

    def _round5_parent_labels(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        max_variants: int,
    ) -> List[str]:
        self._refresh_candidate_registry_for_session(session)
        requested: List[str] = []
        candidate = self._resolve_candidate(
            session,
            payload.get("candidate_id"),
            str(payload.get("candidate_label") or "").strip(),
        )
        if candidate is not None:
            requested.append(candidate.label)
        elif payload.get("candidate_label"):
            requested.append(str(payload.get("candidate_label")).strip())
        requested.extend(str(label) for label in list(payload.get("parent_labels") or []) if label)
        requested.append("anchor_reference")
        selected: List[str] = []
        for label in requested:
            if not label or label in selected:
                continue
            spec = self.candidate_registry.get(label)
            if spec is None:
                continue
            product_family = str(spec.product_family or "")
            path = Path(spec.path)
            if product_family == "round5" or label == "anchor_reference" or path.name == "algorithm.py":
                selected.append(label)
            if len(selected) >= max(1, min(2, max_variants)):
                break
        return selected or ["anchor_reference"]

    def _round5_recipe_specs_for_mode(self, source: str, mode: str) -> List[Dict[str, Any]]:
        specs = self._algorithm_experiment_variant_specs(source)
        normalized_mode = mode if mode in {"auto", "structural_only", "numeric_only", "motif_only", "ablation_only"} else "auto"
        if normalized_mode == "ablation_only":
            return [
                spec
                for spec in specs
                if str(spec.get("variant_key") or "").endswith("_off")
                or "off" in str(spec.get("variant_key") or "")
            ]
        if normalized_mode == "numeric_only":
            return [
                spec
                for spec in specs
                if not (
                    str(spec.get("variant_key") or "").endswith("_off")
                    or "off" in str(spec.get("variant_key") or "")
                )
            ]
        if normalized_mode == "motif_only":
            return [
                spec
                for spec in specs
                if any(token in str(spec.get("variant_key") or "") for token in ("iv", "risk", "factor"))
            ]
        return specs

    def _materialize_round5_synthesis_variant(
        self,
        *,
        parent_label: str,
        parent_spec: CandidateSpec,
        base_source: str,
        spec: Dict[str, Any],
        source: str,
    ) -> Optional[Dict[str, Any]]:
        mutated = base_source
        replacements = list(spec.get("replacements") or [])
        for old, new in replacements:
            old_text = str(old)
            count = mutated.count(old_text)
            if count != 1:
                return None
            mutated = mutated.replace(old_text, str(new), 1)
        variant_key = self._safe_algorithm_variant_key(str(spec.get("variant_key") or spec.get("label") or "variant"))
        parent_key = self._safe_algorithm_variant_key(parent_label)
        label = f"round5_{variant_key}__{parent_key}"
        metadata = {
            "recipe": f"round5_{variant_key}",
            "family": "round5",
            "product_family": "round5",
            "kind": "round5_algorithm_template",
            "source": source,
            "parent_labels": [parent_label],
            "variant_key": variant_key,
            "thesis": str(spec.get("thesis") or ""),
            "modifications": list(spec.get("modifications") or []),
            "components": {
                "round": "ROUND_5",
                "base_parent": parent_label,
                "base_parent_kind": parent_spec.kind,
                "base_parent_family": parent_spec.product_family,
                "generator": "round5_current_algorithm_knob_grid",
                "replacement_count": len(replacements),
            },
        }
        metadata = generated_candidate_semantic_metadata(label, metadata, mutated)
        path = generated_candidate_path_for_label(label)
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized = candidate_label_header(label) + candidate_metadata_header(metadata) + mutated
        path.write_text(serialized)
        compile(serialized, str(path), "exec")
        self.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=str(spec.get("thesis") or label),
            kind="round5_algorithm_template",
            product_family="round5",
            source=source,
        )
        return {
            "label": label,
            "path": str(path),
            "thesis": str(spec.get("thesis") or ""),
            "family": "round5",
            "product_family": "round5",
            "kind": "round5_algorithm_template",
            "recipe": f"round5_{variant_key}",
            "parent_labels": [parent_label],
            "variant_key": variant_key,
            "modifications": list(spec.get("modifications") or []),
            "semantic_fingerprint": metadata.get("semantic_fingerprint"),
            "clone_cluster_id": metadata.get("clone_cluster_id"),
        }

    def _synthesize_round5_candidates(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        max_variants: int,
        mode: str,
        snapshot_key: str,
        batch_prefix: str,
        source: str,
    ) -> Dict[str, Any]:
        parents = self._round5_parent_labels(session, payload, max_variants=max_variants)
        excluded_prior_labels = self._round3_synthesis_exclude_labels(session, payload)
        pre_synthesis_forecast = {
            "forecast_kind": "round5_current_algorithm_knob_grid",
            "parent_labels": parents,
            "mode": mode,
            "max_variants": max_variants,
        }
        variants: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []
        for parent_label in parents:
            parent_spec = self.candidate_registry.get(parent_label)
            if parent_spec is None:
                skipped.append({"parent_label": parent_label, "reason": "missing_parent_spec"})
                continue
            parent_path = Path(parent_spec.path)
            if not parent_path.exists() or not parent_path.is_file():
                skipped.append({"parent_label": parent_label, "reason": "missing_parent_path"})
                continue
            base_source = self._strip_candidate_headers_from_source(parent_path.read_text())
            for spec in self._round5_recipe_specs_for_mode(base_source, mode):
                if len(variants) >= max_variants:
                    break
                variant_key = self._safe_algorithm_variant_key(str(spec.get("variant_key") or spec.get("label") or "variant"))
                label = f"round5_{variant_key}__{self._safe_algorithm_variant_key(parent_label)}"
                if label in excluded_prior_labels:
                    skipped.append({"label": label, "reason": "excluded_prior_label"})
                    continue
                variant = self._materialize_round5_synthesis_variant(
                    parent_label=parent_label,
                    parent_spec=parent_spec,
                    base_source=base_source,
                    spec=spec,
                    source=source,
                )
                if variant is None:
                    skipped.append({"label": label, "reason": "replacement_guard_failed"})
                    continue
                variants.append(variant)
            if len(variants) >= max_variants:
                break
        self._refresh_candidate_registry_for_session(session)
        realized_synthesis_coverage = self._realized_synthesis_cluster_coverage(variants, pre_synthesis_forecast)
        snapshot = {
            "round": "ROUND_5",
            "parent_labels": parents,
            "variant_count": len(variants),
            "mode": mode,
            "variants": variants,
            "skipped_variants": skipped,
            "excluded_prior_label_count": len(excluded_prior_labels),
            "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
            "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
            "legacy_pepper_osmium_synthesis_disabled": True,
            "first_class_round5_synthesis": True,
            "next_action": "run_round5_replay_batch" if variants else "run_algorithm_autoresearch_experiments",
        }
        session.evidence_snapshots[snapshot_key] = snapshot
        if variants:
            session.generated_batches.append(
                {
                    "batch_id": f"{batch_prefix}_{len(session.generated_batches) + 1:03d}",
                    "batch_role": "generator",
                    "focus_family": "round5",
                    "candidate_labels": [variant["label"] for variant in variants],
                    "eligible_candidate_labels": [variant["label"] for variant in variants],
                    "proposals": variants,
                    "source": source,
                    "pre_synthesis_coverage_forecast": pre_synthesis_forecast,
                    "realized_synthesis_cluster_coverage": realized_synthesis_coverage,
                    "generated_at": utc_now_iso(),
                }
            )
            snapshot["candidate_preflight"] = self._apply_candidate_preflight_to_generated_batch(
                session,
                len(session.generated_batches) - 1,
                source_context=source,
            )
        else:
            snapshot["candidate_preflight"] = {
                "status": "skipped",
                "reason": "no_round5_variants_materialized",
                "candidate_count": 0,
                "pass_count": 0,
                "fail_count": 0,
            }
        return snapshot

    def _retag_round4_generated_variants(self, variants: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        retagged: List[Dict[str, Any]] = []
        for variant in variants:
            updated = dict(variant)
            path_raw = str(updated.get("path") or "")
            path = Path(path_raw) if path_raw else None
            label = str(updated.get("label") or (path.stem if path is not None else "round4_candidate"))
            round4_label = f"round4_{label[len('round3_'):]}" if label.startswith("round3_") else label.replace("round3", "round4", 1)
            metadata = candidate_metadata_for_path(path) if path is not None and path.exists() and path.is_file() else {}
            metadata = {**metadata, **{key: value for key, value in updated.items() if key not in {"path", "label", "thesis"}}}
            components = metadata.get("components", {})
            if not isinstance(components, dict):
                components = {}
            original_recipe = str(metadata.get("recipe") or "")
            components = {
                **components,
                "round": "ROUND_4",
                "source_product_surface": "ROUND_3",
                "counterparty_identity_required": True,
                "source_round3_label": label,
                "source_round3_recipe": original_recipe,
            }
            metadata["family"] = "round4"
            metadata["round"] = "ROUND_4"
            metadata["components"] = components
            if original_recipe.startswith("round3_"):
                metadata["recipe"] = f"round4_{original_recipe[len('round3_'):]}"
            if str(metadata.get("campaign_id") or "").startswith("round3_"):
                campaign = str(metadata.get("campaign_id") or "")
                metadata["campaign_id"] = f"round4_{campaign[len('round3_'):]}"
            for identity_key in (
                "semantic_fingerprint",
                "semantic_fingerprint_version",
                "clone_cluster_id",
                "clone_cluster_version",
                "lineage_key",
                "lineage_version",
            ):
                metadata.pop(identity_key, None)
            if path is not None and path.exists() and path.is_file():
                original = path.read_text()
                lines = original.splitlines(keepends=True)
                body_start = 0
                if body_start < len(lines) and lines[body_start].startswith("# Candidate Label:"):
                    body_start += 1
                if body_start < len(lines) and lines[body_start].startswith("# Candidate Metadata:"):
                    body_start += 1
                body = "".join(lines[body_start:])
                round4_path = generated_candidate_path_for_label(round4_label)
                durable_metadata = durable_synthesis_metadata(round4_label, metadata, body)
                durable_metadata["round"] = "ROUND_4"
                serialized = candidate_label_header(round4_label) + candidate_metadata_header(durable_metadata) + body
                try:
                    round4_path.write_text(serialized)
                    compile(serialized, str(round4_path), "exec")
                except (OSError, SyntaxError, ValueError):
                    round4_path.unlink(missing_ok=True)
                    continue
                metadata = durable_metadata
                path = round4_path
            updated.update(metadata)
            updated["label"] = round4_label
            if path is not None:
                updated["path"] = str(path)
            retagged.append(updated)
        return retagged

    def _round3_pre_synthesis_coverage_forecast(
        self,
        parent_labels: List[str],
        *,
        mode: str,
        max_variants: int,
    ) -> Dict[str, Any]:
        recipes = [
            "round3_deep_cliff_guard",
            "round3_hydrogel_queue_sleeve",
            "round3_vev5000_strict_filter",
            "round3_velvet_delta_hedge",
            "round3_deep_parity_off",
            "round3_hydrogel_queue_tighter",
            "round3_deep_reservation_soft",
            "round3_deep_reservation_strong",
            "round3_deep_edge_strict",
            "round3_deep_queue_confident",
            "round3_deep_taker_probe_off",
            "round3_deep_taker_probe_strict",
            "round3_iv_5200_5300_off",
            "round3_iv_tail_off",
            "round3_iv_entry_tight",
            "round3_iv_flow_only",
            "round3_vev5000_cover_only",
            "round3_hydrogel_counterparty_short",
            "round3_velvet_delta_dampener",
        ]
        if mode == "motif_only":
            recipes = [
                "round3_hydrogel_queue_sleeve",
                "round3_hydrogel_counterparty_short",
                "round3_velvet_delta_hedge",
                "round3_velvet_delta_dampener",
            ]
        elif mode == "ablation_only":
            recipes = [
                "round3_deep_parity_off",
                "round3_deep_taker_probe_off",
                "round3_hydrogel_queue_off",
                "round3_iv_5200_5300_off",
                "round3_iv_tail_off",
                "round3_vev5000_cover_only",
            ]
        elif mode == "numeric_only":
            recipes = [
                "round3_hydrogel_queue_tighter",
                "round3_deep_cliff_guard",
                "round3_deep_reservation_soft",
                "round3_deep_reservation_strong",
                "round3_deep_edge_strict",
                "round3_iv_entry_tight",
            ]
        elif mode == "structural_only":
            recipes = [
                "round3_deep_cliff_guard",
                "round3_vev5000_strict_filter",
                "round3_deep_parity_off",
                "round3_deep_taker_probe_off",
                "round3_deep_taker_probe_strict",
                "round3_iv_flow_only",
                "round3_velvet_delta_dampener",
            ]
        forecast_rows = [
            {"recipe": recipe, "parent_label": parent_label}
            for parent_label in parent_labels[:4]
            for recipe in recipes
        ]
        return {
            "planner_kind": "round3_template_synthesis_coverage",
            "forecast_is_authoritative": False,
            "round": "ROUND_3",
            "parent_labels": parent_labels,
            "mode": mode,
            "max_variants": max_variants,
            "expected_distinct_cluster_count": min(max_variants, len(recipes)),
            "candidate_recipe_forecast": recipes[:max_variants],
            "candidate_recipe_parent_forecast": forecast_rows[:max_variants],
            "legacy_recipe_families_excluded": ["pepper", "osmium"],
        }

    def _generate_candidate_batch_internal(
        self,
        session: SessionState,
        batch_size: int,
        include_rejected: bool,
        focus_family: Optional[str],
        exclude_labels: set[str],
        include_historical_controls: bool,
        persist: bool,
        allow_quarantined: bool = False,
    ) -> Dict[str, Any]:
        batch_size = max(1, batch_size)
        focus_family = focus_family or self._session_focus_family(session)
        shared_history = self._shared_idea_history()
        shared_round_aware = self._shared_round_aware_history()
        shared_official = self._shared_official_history()
        history_data = self.history_store.load()
        metadata_by_label: Dict[str, Dict[str, Any]] = {}
        current_labels = {candidate.label for candidate in session.candidate_frontier}
        rejected_labels = {item.get("label") for item in session.rejected_candidates}
        previously_generated = {
            label
            for batch in session.generated_batches
            for label in batch.get("candidate_labels", [])
        }
        official_records = session.evidence_snapshots.get("official_records", {})
        motif_panel_results = self._motif_panel_results(session)
        saturation_plan = self._generation_saturation_plan(
            session,
            batch_size=batch_size,
            focus_family=focus_family,
            history_data=history_data,
        )
        campaign_plan = self._next_alpha_campaigns(session, history_data=history_data)
        round3_only = self._is_round3_session(session)
        round4_only = self._is_round4_session(session)

        proposals: List[Dict[str, Any]] = []
        preflight_blocked: List[Dict[str, Any]] = []
        preflight_checked = 0
        preflight_passed = 0
        for spec in self.candidate_registry.values():
            if round3_only and spec.product_family != "round3":
                continue
            if round4_only and spec.product_family != "round4":
                continue
            if not round3_only and not round4_only and spec.product_family in {"round3", "round4"}:
                continue
            preflight_checked += 1
            preflight_block = self._candidate_preflight_block_for_spec(spec)
            if preflight_block is not None:
                preflight_blocked.append(preflight_block)
                continue
            preflight_passed += 1
            metadata = metadata_by_label.setdefault(spec.label, candidate_metadata_for_path(Path(spec.path)))
            context = self._candidate_context_for_spec(spec, metadata=metadata, history_data=history_data)
            score, reasons, trust_vetoes = self._score_candidate_spec(
                spec,
                context,
                shared_history,
                current_labels,
                rejected_labels,
                previously_generated,
                official_records,
                shared_round_aware,
                shared_official,
                motif_panel_results,
                include_rejected,
                focus_family,
                exclude_labels,
                include_historical_controls,
                session.session_role,
                allow_quarantined=allow_quarantined,
                history_data=history_data,
            )
            if score is None:
                continue
            proposal = {
                "label": spec.label,
                "path": spec.path,
                "kind": spec.kind,
                "product_family": spec.product_family,
                "score": score,
                "reasons": reasons,
                "thesis": spec.thesis,
                "recipe": context["recipe"],
                "parent_labels": context["parent_labels"],
                "semantic_fingerprint": context["semantic_fingerprint"],
                "clone_cluster_id": context["clone_cluster_id"],
                "lineage_key": context["lineage_key"],
                "motif_ancestry": context["motif_ancestry"],
                "trust_vetoes": trust_vetoes,
            }
            self._apply_generation_saturation_to_proposal(proposal, saturation_plan)
            self._apply_campaign_steering_to_proposal(proposal, campaign_plan)
            proposals.append(
                proposal
            )

        proposals.sort(key=lambda item: (item["score"], item["label"]), reverse=True)
        cluster_coverage_plan = self._semantic_cluster_coverage_plan(
            session,
            proposals,
            batch_size=batch_size,
            history_data=history_data,
        )
        self._apply_cluster_coverage_to_proposals(proposals, cluster_coverage_plan, history_data=history_data)
        proposals.sort(key=lambda item: (item["score"], item["label"]), reverse=True)
        selected = self._select_diverse_batch(
            proposals,
            batch_size,
            focus_family,
            saturation_plan=saturation_plan,
            cluster_coverage_plan=cluster_coverage_plan,
        )
        realized_cluster_coverage = self._realized_cluster_coverage(selected, cluster_coverage_plan)

        batch = {
            "batch_id": f"gen_{len(session.generated_batches) + 1:03d}",
            "batch_role": "evaluation",
            "focus_family": focus_family,
            "exclude_labels": sorted(exclude_labels),
            "include_historical_controls": include_historical_controls,
            "allow_quarantined": allow_quarantined,
            "saturation_plan": saturation_plan,
            "next_alpha_campaigns": campaign_plan,
            "cluster_coverage_plan": cluster_coverage_plan,
            "realized_cluster_coverage": realized_cluster_coverage,
            "candidate_labels": [item["label"] for item in selected],
            "proposals": selected,
            "preflight_blocked_candidate_labels": [str(item.get("label")) for item in preflight_blocked if item.get("label")],
            "preflight_blocked_candidates": preflight_blocked,
            "candidate_preflight": {
                "candidate_count": preflight_checked,
                "pass_count": preflight_passed,
                "fail_count": len(preflight_blocked),
                "status": "pass" if not preflight_blocked else "blocked",
                "source_context": "candidate_generation",
                "blocked_candidate_labels": [str(item.get("label")) for item in preflight_blocked if item.get("label")],
                "generated_at": utc_now_iso(),
            },
        }
        session.evidence_snapshots["candidate_generation"] = batch
        if persist:
            session.generated_batches.append(batch)
        return batch

    def _score_candidate_spec(
        self,
        spec: CandidateSpec,
        context: Dict[str, Any],
        shared_history: Dict[str, Dict[str, Any]],
        current_labels: set,
        rejected_labels: set,
        previously_generated: set,
        official_records: Dict[str, Dict[str, Any]],
        shared_round_aware: Dict[str, Dict[str, Any]],
        shared_official: Dict[str, Dict[str, Any]],
        motif_panel_results: Dict[str, Dict[str, Any]],
        include_rejected: bool,
        focus_family: str,
        exclude_labels: set[str],
        include_historical_controls: bool,
        session_role: str,
        allow_quarantined: bool = False,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> tuple[Optional[float], List[str], List[Dict[str, Any]]]:
        reasons: List[str] = []
        trust_vetoes: List[Dict[str, Any]] = []
        score = 0.0
        if spec.label == "anchor_reference" or spec.label in current_labels:
            return None, [], trust_vetoes
        if spec.label in exclude_labels:
            return None, [], trust_vetoes
        if focus_family == "round4":
            focus_family = "round3"
            if spec.product_family == "round3":
                score += 8.0
                reasons.append("round4_reuses_round3_product_surface")
        if spec.label in rejected_labels and not include_rejected:
            return None, [], trust_vetoes
        if not include_historical_controls and session_role == "evaluation" and spec.kind == "historical_reference":
            return None, [], trust_vetoes
        candidate_history = self._history_candidate_summary(spec.label, history_data)
        family_history = (
            self._family_summary_from_history(spec.kind, spec.product_family, history_data)
            if history_data is not None
            else self.history_store.family_summary(spec.kind, spec.product_family)
        )
        quarantine = (
            self._quarantine_for_candidate_from_history(spec.label, spec.kind, spec.product_family, history_data)
            if history_data is not None
            else self.history_store.quarantine_for_candidate(spec.label, spec.kind, spec.product_family)
        )
        if quarantine.get("blocked") and not allow_quarantined:
            return None, [], [{"code": reason} for reason in quarantine.get("reasons", [])]

        if spec.product_family == focus_family:
            score += 30.0
            reasons.append("matches_session_focus")
        elif spec.product_family == "mixed":
            score += 12.0
            reasons.append("mixed_family")

        if spec.label not in previously_generated:
            score += 18.0
            reasons.append("not_yet_generated")
        else:
            score -= 8.0
            reasons.append("already_generated")

        panel_result = motif_panel_results.get(spec.label)
        if spec.kind == "motif_combo" and panel_result is None:
            return None, [], trust_vetoes

        if spec.kind == "motif_combo":
            score += 20.0
            reasons.append("motif_combo")
        elif spec.kind == "motif_ablation":
            score += 18.0
            reasons.append("motif_ablation")
        elif spec.kind == "structural_blend":
            score += 16.0
            reasons.append("structural_blend")
        elif spec.kind == "structural_isolate":
            score += 10.0
            reasons.append("structural_isolate")
        elif spec.kind == "structural_ablation":
            score += 14.0
            reasons.append("structural_ablation")
        elif spec.kind == "numeric_mutation":
            score += 4.0
            reasons.append("numeric_mutation")
        elif context.get("recipe") in {
            "pepper_carry_exit",
            "pepper_adverse_selection_exit",
            "pepper_inventory_carry_continuation",
            "osmium_execution_first",
            "osmium_spread_state_taker_timing",
            "osmium_passive_to_taker_flip",
            "round3_deep_cliff_guard",
            "round3_hydrogel_queue_sleeve",
            "round3_hydrogel_queue_tighter",
            "round3_vev5000_strict_filter",
            "round3_velvet_delta_hedge",
            "round3_deep_parity_off",
            "round3_hydrogel_queue_off",
        }:
            score += 38.0
            reasons.append("campaign_template")

        history = shared_history.get(spec.label)
        if history is None:
            score += 12.0
            reasons.append("unexplored_in_shared_history")
        else:
            verdict = history.get("suite_verdict")
            if verdict == "needs_human_review":
                score += 20.0
                reasons.append("human_review_candidate")
            elif verdict == "eligible_for_official_batch":
                score += 24.0
                reasons.append("eligible_candidate")
            elif verdict == "indistinguishable_local":
                score -= 10.0
                reasons.append("indistinguishable_local")
            elif verdict == "reject_local":
                score -= 18.0
                reasons.append("reject_local_history")
            min_q1 = history.get("min_q1_total_pnl_delta")
            if min_q1 is not None and float(min_q1) < 0.0:
                score -= 10.0
                reasons.append("negative_q1_history")

        round_aware = shared_round_aware.get(spec.label)
        if round_aware is not None:
            verdict = round_aware.get("verdict")
            if verdict == "portable_upgrade":
                score += 24.0
                reasons.append("shared_round_portable_upgrade")
            elif verdict == "self_check_pass":
                score += 12.0
                reasons.append("shared_round_self_check")
            elif verdict == "round2_specialist":
                score += 6.0
                reasons.append("shared_round_specialist")
            elif verdict == "reject_local":
                score -= 22.0
                reasons.append("shared_round_reject")
            worst_total = round_aware.get("round2_worst_total_pnl_delta")
            if worst_total is not None and float(worst_total) < 0.0:
                score -= 10.0
                reasons.append("shared_round_negative_total")

        shared_official_row = shared_official.get(spec.label)
        if shared_official_row is not None:
            mean_profit_delta = shared_official_row.get("mean_profit_delta")
            q1_profit_delta = shared_official_row.get("q1_profit_delta")
            if mean_profit_delta is not None and float(mean_profit_delta) < 0.0:
                score -= 18.0
                reasons.append("shared_official_negative")
            if q1_profit_delta is not None and float(q1_profit_delta) < 0.0:
                score -= 10.0
                reasons.append("shared_official_q1_negative")
            mean_pepper_delta = shared_official_row.get("mean_pepper_delta")
            if mean_pepper_delta is not None and float(mean_pepper_delta) < 0.0:
                score -= min(12.0, abs(float(mean_pepper_delta)) / 100.0)
                reasons.append("shared_official_pepper_leak")

        if spec.label in official_records:
            record = official_records[spec.label]
            if record.get("median_profit_delta_vs_baseline") is not None and float(record["median_profit_delta_vs_baseline"]) >= 0.0:
                score += 22.0
                reasons.append("official_positive")
            else:
                score -= 25.0
                reasons.append("official_negative")

        if candidate_history:
            if int(candidate_history.get("official_negative_count", 0)) > 0 and int(candidate_history.get("official_positive_count", 0)) == 0:
                trust_vetoes.append({"code": "history_official_negative"})
            if int(candidate_history.get("round_reject_count", 0)) > 0:
                score -= 16.0
                reasons.append("history_round_reject")
            if int(candidate_history.get("local_reject_count", 0)) >= 2:
                trust_vetoes.append({"code": "history_repeat_local_reject"})
            if int(candidate_history.get("motif_panel_reject_count", 0)) > 0:
                score -= 12.0
                reasons.append("history_panel_reject")
            score += min(10.0, float(candidate_history.get("official_positive_count", 0)) * 4.0)
            score += min(8.0, float(candidate_history.get("round_portable_count", 0)) * 2.0)
            score += min(6.0, float(candidate_history.get("local_pass_count", 0)) * 1.5)
            if candidate_history.get("latest_promotion_decision") == "promote":
                score += 16.0
                reasons.append("history_promoted")
            elif candidate_history.get("latest_promotion_decision") == "reject":
                score -= 8.0
                reasons.append("history_rejected")

        if family_history:
            score += min(8.0, float(family_history.get("official_positive_count", 0)) * 2.0)
            score -= min(10.0, float(family_history.get("official_negative_count", 0)) * 1.5)
            if float(family_history.get("round_portable_count", 0)) > 0:
                score += min(6.0, float(family_history.get("round_portable_count", 0)))
                reasons.append("family_portable")
            if float(family_history.get("round_reject_count", 0)) > 0:
                score -= min(6.0, float(family_history.get("round_reject_count", 0)))
                reasons.append("family_round_reject")

        if panel_result is not None:
            if panel_result.get("degraded"):
                trust_vetoes.append({"code": "panel_degraded"})
                if panel_result.get("gate_blocked", False):
                    return None, [], trust_vetoes
            decision = panel_result.get("decision")
            if decision == "pass":
                score += 26.0
                reasons.append("motif_panel_pass")
            elif decision == "review":
                score += 6.0
                reasons.append("motif_panel_review")
            elif decision == "reject":
                if spec.kind in {"motif_combo", "motif_ablation"}:
                    return None, [], trust_vetoes + [{"code": "motif_panel_reject"}]
                score -= 20.0
                reasons.append("motif_panel_reject")
            activation_rate = panel_result.get("activation_rate")
            if activation_rate is not None:
                score += min(12.0, float(activation_rate) * 12.0)
                reasons.append("motif_panel_activation")
            containment_rate = panel_result.get("containment_rate")
            if containment_rate is not None and float(containment_rate) < 0.75:
                score -= 8.0
                reasons.append("motif_panel_containment_soft_fail")
            comparison = panel_result.get("comparison_to_parents", {})
            if isinstance(comparison, dict):
                activation_delta = comparison.get("activation_delta_vs_best_parent")
                if activation_delta is not None and float(activation_delta) > 0.0:
                    score += min(8.0, float(activation_delta) * 20.0)
                    reasons.append("parent_activation_upgrade")
                containment_delta = comparison.get("containment_delta_vs_best_parent")
                if containment_delta is not None and float(containment_delta) < -0.05:
                    trust_vetoes.append({"code": "parent_containment_regression"})

        if context.get("semantic_fingerprint"):
            score += 3.0
        if context.get("clone_cluster_id"):
            score += 2.0
        if context.get("recipe") in {
            "leave_one_sleeve_out",
            "single_motif_ablation",
            "replace_only_pepper_leg",
            "replace_only_osmium_leg",
            "pepper_carry_exit",
            "pepper_adverse_selection_exit",
            "pepper_inventory_carry_continuation",
            "osmium_execution_first",
            "osmium_spread_state_taker_timing",
            "osmium_passive_to_taker_flip",
            "round3_deep_cliff_guard",
            "round3_hydrogel_queue_sleeve",
            "round3_hydrogel_queue_tighter",
            "round3_vev5000_strict_filter",
            "round3_velvet_delta_hedge",
            "round3_deep_parity_off",
            "round3_hydrogel_queue_off",
        }:
            score += 10.0
            reasons.append("causal_ablation")

        return score, reasons, trust_vetoes

    def _candidate_context_for_spec(
        self,
        spec: CandidateSpec,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        metadata = metadata if metadata is not None else candidate_metadata_for_path(Path(spec.path))
        parent_labels = [str(item) for item in metadata.get("parent_labels", []) if item]
        motif_ancestry = tuple(sorted(parent_labels[:2])) if parent_labels else (spec.label,)
        return {
            "recipe": str(metadata.get("recipe") or spec.kind),
            "parent_labels": parent_labels,
            "semantic_fingerprint": metadata.get("semantic_fingerprint"),
            "clone_cluster_id": metadata.get("clone_cluster_id")
            or self._history_candidate_summary(spec.label, history_data).get("clone_cluster_id"),
            "lineage_key": metadata.get("lineage_key") or sha256_text(stable_json({"label": spec.label, "parents": parent_labels, "kind": spec.kind}))[:16],
            "motif_ancestry": motif_ancestry,
        }

    def _generation_saturation_plan(
        self,
        session: SessionState,
        *,
        batch_size: int,
        focus_family: str,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        history = history_data or self.history_store.load()
        family_rows: Dict[str, Dict[str, Any]] = {}
        recipe_rows: Dict[str, Dict[str, Any]] = {}

        def add_row(bucket: Dict[str, Dict[str, Any]], key: str, row: Dict[str, Any]) -> None:
            target = bucket.setdefault(
                key,
                {
                    "key": key,
                    "unique_label_count": 0,
                    "seen_count": 0,
                    "round_portable_count": 0,
                    "round_reject_count": 0,
                    "local_pass_count": 0,
                    "local_reject_count": 0,
                    "official_positive_count": 0,
                    "official_negative_count": 0,
                    "wait_official_count": 0,
                },
            )
            target["unique_label_count"] += 1
            for count_key in (
                "seen_count",
                "round_portable_count",
                "round_reject_count",
                "local_pass_count",
                "local_reject_count",
                "official_positive_count",
                "official_negative_count",
            ):
                target[count_key] += int(row.get(count_key, 0) or 0)
            if row.get("latest_promotion_decision") == "wait_official":
                target["wait_official_count"] += 1

        for row in history.get("candidates", {}).values():
            if not isinstance(row, dict):
                continue
            family = str(row.get("product_family") or "mixed")
            recipe = str(row.get("recipe") or row.get("kind") or "candidate")
            add_row(family_rows, family, row)
            add_row(recipe_rows, recipe, row)

        family_profiles = {
            key: self._saturation_profile(value, group_type="family", batch_size=batch_size, focus_family=focus_family)
            for key, value in family_rows.items()
        }
        recipe_profiles = {
            key: self._saturation_profile(value, group_type="recipe", batch_size=batch_size, focus_family=focus_family)
            for key, value in recipe_rows.items()
        }
        crowded_mixed = bool(
            family_profiles.get("mixed", {}).get("saturated")
            or recipe_profiles.get("cross_product_blend", {}).get("saturated")
            or recipe_profiles.get("structural_blend", {}).get("saturated")
        )
        return {
            "batch_size": batch_size,
            "focus_family": focus_family,
            "family_profiles": family_profiles,
            "recipe_profiles": recipe_profiles,
            "crowded_mixed_blend": crowded_mixed,
            "rules": {
                "stall_min_unique_labels": 8,
                "stall_min_portable_trials": 8,
                "stall_max_portable_rate_upper_bound": 0.20,
                "under_tested_max_unique_labels": 3,
                "under_tested_max_trials": 3,
                "mixed_blend_extra_penalty": 18.0,
            },
        }

    def _synthesis_recipe_budget_controls(
        self,
        session: SessionState,
        payload: Dict[str, Any],
        *,
        max_variants: int,
    ) -> Dict[str, Any]:
        explicit = payload.get("recipe_budget_controls") or session.constraints.get("recipe_budget_controls") or {}
        controls: Dict[str, Any] = {
            "max_by_recipe": {},
            "max_by_family": {},
            "max_by_recipe_family": {},
            "blocked_recipes": [],
            "blocked_recipe_families": [],
            "source": "derived_from_saturation_and_campaigns",
        }
        if isinstance(explicit, dict):
            for key in ("max_by_recipe", "max_by_family", "max_by_recipe_family"):
                if isinstance(explicit.get(key), dict):
                    for k, v in explicit[key].items():
                        try:
                            controls[key][str(k)] = max(0, int(v))
                        except (TypeError, ValueError):
                            continue
            for key in ("blocked_recipes", "blocked_recipe_families"):
                if isinstance(explicit.get(key), list):
                    controls[key] = list(explicit[key])
            if explicit:
                controls["source"] = "explicit_plus_derived"

        focus_family = self._session_focus_family(session)
        saturation_plan = self._generation_saturation_plan(session, batch_size=max_variants, focus_family=focus_family)
        for recipe, profile in saturation_plan.get("recipe_profiles", {}).items():
            if not isinstance(profile, dict) or not profile.get("saturated"):
                continue
            controls["max_by_recipe"].setdefault(str(recipe), 0)
        if saturation_plan.get("crowded_mixed_blend"):
            controls["max_by_recipe"].setdefault("cross_product_blend", 0)
            controls["max_by_recipe"].setdefault("mixed_motif_combo", max(0, min(1, max_variants // 6)))

        campaigns = self._next_alpha_campaigns(session)
        desired_recipes = {
            recipe
            for campaign in campaigns.get("campaigns", [])
            for recipe in campaign.get("preferred_recipes", [])
        }
        for recipe in desired_recipes:
            controls["max_by_recipe"].setdefault(str(recipe), max(1, max_variants // 2))
        if self._is_round3_session(session):
            legacy_recipes = [
                "pepper_carry_exit",
                "pepper_adverse_selection_exit",
                "pepper_inventory_carry_continuation",
                "osmium_execution_first",
                "osmium_spread_state_taker_timing",
                "osmium_passive_to_taker_flip",
                "cross_product_blend",
                "mixed_motif_combo",
                "motif_combo",
                "family_isolate",
                "single_motif_ablation",
                "leave_one_sleeve_out",
                "dependency_ablation",
            ]
            controls["blocked_recipes"] = self._dedupe([*controls["blocked_recipes"], *legacy_recipes])
            controls["max_by_family"].setdefault("pepper", 0)
            controls["max_by_family"].setdefault("osmium", 0)
            controls["max_by_family"].setdefault("mixed", 0)
        controls["saturation_plan"] = saturation_plan
        controls["campaign_plan"] = campaigns
        return controls

    def _next_alpha_campaigns(
        self,
        session: SessionState,
        limit: int = 5,
        *,
        history_data: Optional[Dict[str, Any]] = None,
        dashboard: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        history = history_data or self.history_store.load()
        dashboard = dashboard or self._promotion_hit_rate_dashboard(
            session,
            limit=25,
            mode="unique_label",
            include_campaigns=False,
            history_data=history,
        )
        if self._is_round3_session(session):
            return {
                "planner_kind": "round3_alpha_campaigns",
                "dashboard_mode": "unique_label",
                "dashboard_count_grain": "unique_candidate_label",
                "campaign_holdout_check": {"round": "ROUND_3", "legacy_round_holdout": False},
                "campaigns": [
                    {
                        "campaign_id": "round3_deep_cliff_guard",
                        "product_family": "round3",
                        "priority": 62.0,
                        "preferred_recipes": ["round3_deep_cliff_guard", "round3_deep_parity_off"],
                        "template_steering_cap": 2,
                        "holdout_status": {},
                        "rationale": "Control latest official deep-call cliff before adding more option exposure.",
                    },
                    {
                        "campaign_id": "round3_uncorrelated_queue_sleeves",
                        "product_family": "round3",
                        "priority": 58.0,
                        "preferred_recipes": [
                            "round3_hydrogel_queue_sleeve",
                            "round3_hydrogel_queue_tighter",
                            "round3_velvet_delta_hedge",
                        ],
                        "template_steering_cap": 2,
                        "holdout_status": {},
                        "rationale": "Use Round 3 top-book flow in HYDROGEL/VELVET instead of stale Pepper/Osmium motifs.",
                    },
                    {
                        "campaign_id": "round3_smile_surface_filters",
                        "product_family": "round3",
                        "priority": 54.0,
                        "preferred_recipes": ["round3_vev5000_strict_filter"],
                        "template_steering_cap": 1,
                        "holdout_status": {},
                        "rationale": "Test smile/time-value filters on VEV_5000 with Round 3 replay gates.",
                    },
                ][:limit],
                "anti_crowding": {
                    "avoid_recipes": [
                        "pepper_carry_exit",
                        "pepper_adverse_selection_exit",
                        "pepper_inventory_carry_continuation",
                        "osmium_execution_first",
                        "osmium_spread_state_taker_timing",
                        "osmium_passive_to_taker_flip",
                        "cross_product_blend",
                        "mixed_motif_combo",
                    ],
                    "prefer_causal_tests": True,
                    "template_recipe_batch_cap": 2,
                },
            }
        family_rows = {str(row.get("key")): row for row in dashboard.get("product_family", [])}
        motif_rows = {str(row.get("key")): row for row in dashboard.get("motif", [])}
        holdout = self._campaign_holdout_check(history)

        def rate(row: Dict[str, Any], key: str) -> float:
            value = row.get(key)
            return -1.0 if value is None else float(value)

        campaigns: List[Dict[str, Any]] = []
        pepper = family_rows.get("pepper", {})
        osmium = family_rows.get("osmium", {})
        causal_rows = [motif_rows.get("single_motif_ablation", {}), motif_rows.get("leave_one_sleeve_out", {})]

        campaigns.append(
            {
                "campaign_id": "pepper_continuation_carry_exit",
                "product_family": "pepper",
                "priority": round(
                    50.0
                    + max(rate(pepper, "portable_upgrade_rate"), 0.0) * 30.0
                    + float(pepper.get("wait_official_count", 0) or 0) * 4.0,
                    3,
                ),
                "preferred_recipes": [
                    "pepper_carry_exit",
                    "pepper_adverse_selection_exit",
                    "pepper_inventory_carry_continuation",
                    "dependency_ablation",
                    "single_motif_ablation",
                    "leave_one_sleeve_out",
                ],
                "template_steering_cap": 1,
                "holdout_status": holdout.get("families", {}).get("pepper", {}),
                "rationale": "Pepper carry continuation, adverse-selection exits, and causal ablations from dashboard-hit family.",
            }
        )
        campaigns.append(
            {
                "campaign_id": "osmium_execution_first",
                "product_family": "osmium",
                "priority": round(
                    48.0
                    + max(rate(osmium, "portable_upgrade_rate"), 0.0) * 28.0
                    + float(osmium.get("local_pass_count", 0) or 0) * 0.5,
                    3,
                ),
                "preferred_recipes": [
                    "osmium_execution_first",
                    "osmium_spread_state_taker_timing",
                    "osmium_passive_to_taker_flip",
                    "family_isolate",
                    "dependency_ablation",
                    "numeric_mutation",
                ],
                "template_steering_cap": 1,
                "holdout_status": holdout.get("families", {}).get("osmium", {}),
                "rationale": "Osmium execution-first, spread-state taker timing, and passive-to-taker flip templates.",
            }
        )
        causal_priority = 46.0
        for row in causal_rows:
            if row:
                causal_priority += max(rate(row, "portable_upgrade_rate"), 0.0) * 12.0
                causal_priority += max(0.0, 4.0 - float(row.get("unique_label_count", 0) or 0))
        campaigns.append(
            {
                "campaign_id": "single_motif_leave_one_sleeve_out",
                "product_family": "mixed",
                "priority": round(causal_priority, 3),
                "preferred_recipes": ["single_motif_ablation", "leave_one_sleeve_out"],
                "template_steering_cap": 0,
                "holdout_status": holdout.get("families", {}).get("mixed", {}),
                "rationale": "Single-motif and leave-one-sleeve-out causal tests for attribution, not recombination.",
            }
        )
        campaigns.append(
            {
                "campaign_id": "under_tested_mechanism_discovery",
                "product_family": self._session_focus_family(session),
                "priority": 44.0,
                "preferred_recipes": ["dependency_ablation", "family_isolate", "single_motif_ablation", "numeric_mutation"],
                "template_steering_cap": 0,
                "holdout_status": holdout.get("families", {}).get(self._session_focus_family(session), {}),
                "rationale": "Force breadth into under-tested mechanisms before more template recombination.",
            }
        )
        campaigns.sort(key=lambda item: (float(item.get("priority", 0.0)), str(item.get("campaign_id"))), reverse=True)
        return {
            "planner_kind": "promotion_dashboard_alpha_campaigns",
            "dashboard_mode": "unique_label",
            "dashboard_count_grain": "unique_candidate_label",
            "campaign_holdout_check": holdout,
            "campaigns": campaigns[:limit],
            "anti_crowding": {
                "avoid_recipes": ["cross_product_blend", "mixed_motif_combo"],
                "prefer_causal_tests": True,
                "template_recipe_batch_cap": 1,
            },
        }

    def _campaign_holdout_check(self, history: Dict[str, Any]) -> Dict[str, Any]:
        rows = [row for row in history.get("candidates", {}).values() if isinstance(row, dict)]
        dated_rows = [
            (self._parse_cache_timestamp(row.get("last_seen_at") or row.get("latest_fresh_at") or row.get("first_seen_at")), row)
            for row in rows
        ]
        dated_rows = [(stamp, row) for stamp, row in dated_rows if stamp is not None]
        dated_rows.sort(key=lambda item: item[0])
        split_index = len(dated_rows) // 2
        early = [row for _, row in dated_rows[:split_index]]
        holdout = [row for _, row in dated_rows[split_index:]]

        def summarize(bucket: List[Dict[str, Any]], family: str) -> Dict[str, Any]:
            subset = [row for row in bucket if str(row.get("product_family") or "mixed") == family]
            portable = sum(int(row.get("round_portable_count", 0) or 0) for row in subset)
            rejects = sum(int(row.get("round_reject_count", 0) or 0) for row in subset)
            official_pos = sum(int(row.get("official_positive_count", 0) or 0) for row in subset)
            official_neg = sum(int(row.get("official_negative_count", 0) or 0) for row in subset)
            trials = portable + rejects
            return {
                "label_count": len(subset),
                "portable_trial_count": trials,
                "portable_upgrade_rate": round(portable / trials, 4) if trials else None,
                "official_trial_count": official_pos + official_neg,
                "official_positive_rate": round(official_pos / (official_pos + official_neg), 4)
                if (official_pos + official_neg)
                else None,
            }

        families: Dict[str, Any] = {}
        for family in sorted({str(row.get("product_family") or "mixed") for row in rows} | {"mixed", "pepper", "osmium"}):
            early_summary = summarize(early, family)
            holdout_summary = summarize(holdout, family)
            enough_holdout = holdout_summary["portable_trial_count"] >= 3 or holdout_summary["official_trial_count"] >= 1
            early_rate = early_summary.get("portable_upgrade_rate")
            holdout_rate = holdout_summary.get("portable_upgrade_rate")
            stable = bool(
                enough_holdout
                and holdout_rate is not None
                and (early_rate is None or holdout_rate >= max(0.0, float(early_rate) - 0.25))
            )
            families[family] = {
                "family": family,
                "early": early_summary,
                "holdout": holdout_summary,
                "enough_holdout_evidence": enough_holdout,
                "stable_across_time_split": stable,
                "campaign_gate": "pass" if stable else ("insufficient_holdout" if not enough_holdout else "unstable_holdout"),
            }
        return {
            "check_kind": "candidate_history_time_split_holdout",
            "split_grain": "candidate_last_seen_at_median",
            "early_count": len(early),
            "holdout_count": len(holdout),
            "families": families,
        }

    def _apply_campaign_steering_to_proposal(
        self,
        proposal: Dict[str, Any],
        campaign_plan: Dict[str, Any],
    ) -> None:
        recipe = str(proposal.get("recipe") or proposal.get("kind") or "")
        family = str(proposal.get("product_family") or "")
        applied: List[str] = []
        for campaign in campaign_plan.get("campaigns", []):
            preferred_recipes = {str(item) for item in campaign.get("preferred_recipes", [])}
            campaign_family = str(campaign.get("product_family") or "")
            if recipe not in preferred_recipes:
                continue
            if campaign_family not in {"mixed", family} and family != "mixed":
                continue
            priority = float(campaign.get("priority", 0.0) or 0.0)
            holdout_status = campaign.get("holdout_status", {}) if isinstance(campaign.get("holdout_status"), dict) else {}
            holdout_gate = str(holdout_status.get("campaign_gate") or "unknown")
            bonus_cap = 12.0 if recipe in {
                "pepper_carry_exit",
                "pepper_adverse_selection_exit",
                "pepper_inventory_carry_continuation",
                "osmium_execution_first",
                "osmium_spread_state_taker_timing",
                "osmium_passive_to_taker_flip",
            } else 18.0
            if holdout_gate != "pass":
                bonus_cap = min(bonus_cap, 8.0)
            bonus = min(bonus_cap, max(3.0, priority / 8.0))
            proposal["score"] = float(proposal["score"]) + bonus
            applied.append(f"{campaign.get('campaign_id')}:{holdout_gate}")
        if recipe in {"cross_product_blend", "mixed_motif_combo"}:
            proposal["score"] = float(proposal["score"]) - 10.0
            applied.append("anti_crowded_mixed_recombination")
        if applied:
            proposal.setdefault("reasons", []).append("alpha_campaign_steering")
            proposal["alpha_campaigns"] = applied

    def _saturation_profile(
        self,
        row: Dict[str, Any],
        *,
        group_type: str,
        batch_size: int,
        focus_family: str,
    ) -> Dict[str, Any]:
        unique_count = int(row.get("unique_label_count", 0) or 0)
        portable = int(row.get("round_portable_count", 0) or 0)
        rejects = int(row.get("round_reject_count", 0) or 0)
        local_pass = int(row.get("local_pass_count", 0) or 0)
        local_reject = int(row.get("local_reject_count", 0) or 0)
        official_positive = int(row.get("official_positive_count", 0) or 0)
        official_negative = int(row.get("official_negative_count", 0) or 0)
        portable_trials = max(0, portable + rejects)
        local_trials = max(0, local_pass + local_reject)
        trials = max(portable_trials, local_trials, official_positive + official_negative)
        portable_rate = (portable / portable_trials) if portable_trials else 0.0
        official_rate = (official_positive / (official_positive + official_negative)) if (official_positive + official_negative) else None
        key = str(row.get("key") or "")
        is_focus = group_type == "family" and key == focus_family
        portable_rate_upper_bound = self._wilson_upper_bound(portable, portable_trials) if portable_trials else 1.0
        saturated = (
            unique_count >= 8
            and portable_trials >= 8
            and portable_rate_upper_bound <= 0.20
            and not (is_focus and portable > rejects)
        )
        under_tested = unique_count <= 3 or trials <= 3
        default_cap = max(1, batch_size // (2 if group_type == "family" else 3))
        cap = max(1, batch_size // (4 if group_type == "family" else 5)) if saturated else default_cap
        penalty = 0.0
        if saturated:
            penalty = 14.0 if group_type == "family" else 10.0
            penalty += min(10.0, max(0, unique_count - 8) * 0.5)
        bonus = 7.0 if under_tested else 0.0
        return {
            **row,
            "trial_count": trials,
            "portable_trial_count": portable_trials,
            "portable_upgrade_rate": round(portable_rate, 4),
            "portable_upgrade_rate_upper_bound": round(portable_rate_upper_bound, 4) if portable_trials else None,
            "official_positive_rate": round(official_rate, 4) if official_rate is not None else None,
            "saturated": saturated,
            "under_tested": under_tested,
            "selection_cap": cap,
            "score_penalty": round(penalty, 3),
            "under_tested_bonus": bonus,
            "saturation_rule": "wilson_upper_bound<=0.20_after_8_round_trials",
        }

    def _wilson_upper_bound(self, successes: int, trials: int, z: float = 1.96) -> float:
        if trials <= 0:
            return 1.0
        p = successes / trials
        denom = 1.0 + (z * z / trials)
        centre = p + (z * z / (2.0 * trials))
        margin = z * ((p * (1.0 - p) / trials + z * z / (4.0 * trials * trials)) ** 0.5)
        return min(1.0, (centre + margin) / denom)

    def _apply_generation_saturation_to_proposal(
        self,
        proposal: Dict[str, Any],
        saturation_plan: Dict[str, Any],
    ) -> None:
        family = str(proposal.get("product_family") or "mixed")
        recipe = str(proposal.get("recipe") or proposal.get("kind") or "candidate")
        family_profile = saturation_plan.get("family_profiles", {}).get(family, {})
        recipe_profile = saturation_plan.get("recipe_profiles", {}).get(recipe, {})
        penalties: List[Dict[str, Any]] = []
        bonuses: List[Dict[str, Any]] = []
        for profile, group_type in ((family_profile, "family"), (recipe_profile, "recipe")):
            if profile.get("saturated"):
                penalty = float(profile.get("score_penalty", 0.0) or 0.0)
                proposal["score"] = float(proposal["score"]) - penalty
                penalties.append({"group_type": group_type, "key": profile.get("key"), "penalty": penalty})
            elif profile.get("under_tested"):
                bonus = float(profile.get("under_tested_bonus", 0.0) or 0.0)
                proposal["score"] = float(proposal["score"]) + bonus
                bonuses.append({"group_type": group_type, "key": profile.get("key"), "bonus": bonus})
        if family == "mixed" and recipe in {"cross_product_blend", "structural_blend"} and saturation_plan.get("crowded_mixed_blend"):
            proposal["score"] = float(proposal["score"]) - 18.0
            penalties.append({"group_type": "mixed_blend", "key": recipe, "penalty": 18.0})
        if penalties:
            proposal.setdefault("reasons", []).append("saturation_penalty")
            proposal["saturation_penalties"] = penalties
        if bonuses:
            proposal.setdefault("reasons", []).append("under_tested_mechanism")
            proposal["under_tested_bonuses"] = bonuses

    def _saturation_cap_for(self, saturation_plan: Dict[str, Any], group_type: str, key: str) -> int:
        if group_type == "family":
            default = max(1, int(saturation_plan.get("batch_size", 1)) // 2)
            profile = saturation_plan.get("family_profiles", {}).get(key, {})
        else:
            default = max(1, int(saturation_plan.get("batch_size", 1)) // 3)
            profile = saturation_plan.get("recipe_profiles", {}).get(key, {})
        return max(1, int(profile.get("selection_cap", default) or default))

    def _least_saturated_fallback_index(
        self,
        proposals: List[Dict[str, Any]],
        selected: List[Dict[str, Any]],
        saturation_plan: Dict[str, Any],
    ) -> int:
        best_index = 0
        best_score: Optional[float] = None
        for index, proposal in enumerate(proposals):
            family = str(proposal.get("product_family") or "mixed")
            recipe = str(proposal.get("recipe") or proposal.get("kind") or "candidate")
            family_count = sum(1 for item in selected if item.get("product_family") == family)
            recipe_count = sum(1 for item in selected if item.get("recipe") == recipe)
            family_cap = self._saturation_cap_for(saturation_plan, "family", family)
            recipe_cap = self._saturation_cap_for(saturation_plan, "recipe", recipe)
            over_cap = max(0, family_count + 1 - family_cap) + max(0, recipe_count + 1 - recipe_cap)
            candidate_score = float(proposal.get("score", 0.0)) - (50.0 * over_cap)
            if best_score is None or candidate_score > best_score:
                best_score = candidate_score
                best_index = index
        return best_index

    def _semantic_cluster_coverage_plan(
        self,
        session: SessionState,
        proposals: List[Dict[str, Any]],
        *,
        batch_size: int,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        history = history_data or self.history_store.load()
        tested_labels = set()
        metrics = session.evidence_snapshots.get("session_metrics", {})
        if isinstance(metrics, dict):
            tested_labels.update(str(label) for label in metrics.get("all_sources_tested_unique_labels", []) if label)
        historical_clusters = {
            str(row.get("clone_cluster_id"))
            for row in history.get("candidates", {}).values()
            if isinstance(row, dict) and row.get("clone_cluster_id") and int(row.get("seen_count", 0) or 0) > 0
        }
        available_clusters = {
            str(item.get("clone_cluster_id"))
            for item in proposals
            if item.get("clone_cluster_id")
        }
        new_clusters = {
            str(item.get("clone_cluster_id"))
            for item in proposals
            if item.get("clone_cluster_id")
            and item.get("clone_cluster_id") not in historical_clusters
            and item.get("label") not in tested_labels
        }
        target = min(batch_size, max(1, int(round(batch_size * 0.8))))
        expected = min(target, len(available_clusters))
        return {
            "planner_kind": "semantic_cluster_coverage",
            "batch_size": batch_size,
            "target_distinct_cluster_count": target,
            "expected_distinct_cluster_count": expected,
            "available_distinct_cluster_count": len(available_clusters),
            "available_new_cluster_count": len(new_clusters),
            "historical_distinct_cluster_count": len(historical_clusters),
            "tested_label_count": len(tested_labels),
            "score_weights": {
                "new_cluster_bonus": 18.0,
                "unseen_label_cluster_bonus": 8.0,
                "target_gap_bonus": 6.0,
            },
        }

    def _apply_cluster_coverage_to_proposals(
        self,
        proposals: List[Dict[str, Any]],
        cluster_coverage_plan: Dict[str, Any],
        *,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> None:
        history = history_data or self.history_store.load()
        historical_clusters = {
            str(row.get("clone_cluster_id"))
            for row in history.get("candidates", {}).values()
            if isinstance(row, dict) and row.get("clone_cluster_id") and int(row.get("seen_count", 0) or 0) > 0
        }
        weights = cluster_coverage_plan.get("score_weights", {})
        for proposal in proposals:
            cluster_id = str(proposal.get("clone_cluster_id") or "")
            if not cluster_id:
                continue
            if cluster_id not in historical_clusters:
                bonus = float(weights.get("new_cluster_bonus", 18.0) or 0.0)
                proposal["score"] = float(proposal["score"]) + bonus
                proposal.setdefault("reasons", []).append("new_semantic_cluster")
                proposal["cluster_coverage_bonus"] = bonus
            else:
                bonus = float(weights.get("unseen_label_cluster_bonus", 8.0) or 0.0)
                proposal["score"] = float(proposal["score"]) + bonus
                proposal.setdefault("reasons", []).append("covered_semantic_cluster")
                proposal["cluster_coverage_bonus"] = bonus

    def _proposal_cluster_coverage_delta(
        self,
        proposal: Dict[str, Any],
        selected: List[Dict[str, Any]],
        cluster_coverage_plan: Dict[str, Any],
    ) -> tuple[float, List[str]]:
        cluster_id = str(proposal.get("clone_cluster_id") or "")
        if not cluster_id:
            return 0.0, []
        selected_clusters = {str(item.get("clone_cluster_id")) for item in selected if item.get("clone_cluster_id")}
        if cluster_id in selected_clusters:
            return -20.0, ["duplicate_semantic_cluster_penalty"]
        target = int(cluster_coverage_plan.get("target_distinct_cluster_count", 0) or 0)
        if len(selected_clusters) < target:
            return 6.0, ["cluster_coverage_target_gap"]
        return 2.0, ["cluster_coverage_surplus"]

    def _realized_cluster_coverage(
        self,
        selected: List[Dict[str, Any]],
        cluster_coverage_plan: Dict[str, Any],
    ) -> Dict[str, Any]:
        clusters = [str(item.get("clone_cluster_id")) for item in selected if item.get("clone_cluster_id")]
        distinct = sorted(set(clusters))
        target = int(cluster_coverage_plan.get("target_distinct_cluster_count", 0) or 0)
        return {
            "selected_count": len(selected),
            "distinct_cluster_count": len(distinct),
            "target_distinct_cluster_count": target,
            "target_met": len(distinct) >= target if target else None,
            "cluster_ids": distinct[:25],
        }

    def _select_diverse_batch(
        self,
        proposals: List[Dict[str, Any]],
        batch_size: int,
        focus_family: str,
        *,
        saturation_plan: Optional[Dict[str, Any]] = None,
        cluster_coverage_plan: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        selected: List[Dict[str, Any]] = []
        saturation_plan = saturation_plan or {}
        cluster_coverage_plan = cluster_coverage_plan or {}
        while proposals and len(selected) < batch_size:
            best_index: Optional[int] = None
            best_score: Optional[float] = None
            for index, proposal in enumerate(proposals):
                family = proposal["product_family"]
                family_count = sum(1 for item in selected if item["product_family"] == family)
                cluster_count = sum(1 for item in selected if item.get("clone_cluster_id") == proposal.get("clone_cluster_id") and proposal.get("clone_cluster_id"))
                recipe_count = sum(1 for item in selected if item.get("recipe") == proposal.get("recipe"))
                ancestry_count = sum(1 for item in selected if item.get("motif_ancestry") == proposal.get("motif_ancestry"))
                family_cap = self._saturation_cap_for(saturation_plan, "family", family)
                recipe_cap = self._saturation_cap_for(saturation_plan, "recipe", str(proposal.get("recipe") or ""))
                if family_count >= family_cap:
                    continue
                if cluster_count >= 1:
                    continue
                if recipe_count >= recipe_cap:
                    continue
                novelty_bonus, novelty_reasons = self._proposal_novelty_delta(proposal, selected, focus_family)
                coverage_bonus, coverage_reasons = self._proposal_cluster_coverage_delta(
                    proposal,
                    selected,
                    cluster_coverage_plan,
                )
                novelty_bonus += coverage_bonus
                novelty_reasons.extend(coverage_reasons)
                candidate_score = float(proposal["score"]) + novelty_bonus
                if best_score is None or candidate_score > best_score:
                    best_score = candidate_score
                    best_index = index
                    proposal["selection_score"] = candidate_score
                    proposal["selection_reasons"] = novelty_reasons
                    proposal["novelty_bonus"] = novelty_bonus
                    proposal["duplicate_ancestry_count"] = ancestry_count
            if best_index is None:
                fallback_index = self._least_saturated_fallback_index(proposals, selected, saturation_plan)
                fallback = proposals.pop(fallback_index)
                fallback["selection_score"] = fallback["score"]
                fallback["selection_reasons"] = ["fallback_fill_least_saturated"]
                fallback["novelty_bonus"] = 0.0
                selected.append(fallback)
                continue
            selected.append(proposals.pop(best_index))
        return selected

    def _proposal_novelty_delta(
        self,
        proposal: Dict[str, Any],
        selected: List[Dict[str, Any]],
        focus_family: str,
    ) -> tuple[float, List[str]]:
        bonus = 0.0
        reasons: List[str] = []
        if not selected:
            if proposal["product_family"] == focus_family:
                bonus += 8.0
                reasons.append("lead_focus_family")
            return bonus, reasons
        if proposal["product_family"] not in {item["product_family"] for item in selected}:
            bonus += 8.0
            reasons.append("novel_family")
        if proposal.get("recipe") not in {item.get("recipe") for item in selected}:
            bonus += 8.0
            reasons.append("novel_recipe")
        if proposal.get("clone_cluster_id") and proposal.get("clone_cluster_id") not in {item.get("clone_cluster_id") for item in selected}:
            bonus += 12.0
            reasons.append("novel_clone_cluster")
        if proposal.get("semantic_fingerprint") and proposal.get("semantic_fingerprint") not in {item.get("semantic_fingerprint") for item in selected}:
            bonus += 6.0
            reasons.append("novel_semantic_fingerprint")
        if proposal.get("motif_ancestry") and proposal.get("motif_ancestry") not in {item.get("motif_ancestry") for item in selected}:
            bonus += 6.0
            reasons.append("novel_motif_ancestry")
        if proposal.get("parent_labels"):
            parent_overlap = max(
                (
                    len(set(proposal.get("parent_labels", [])) & set(item.get("parent_labels", [])))
                    for item in selected
                ),
                default=0,
            )
            if parent_overlap == 0:
                bonus += 6.0
                reasons.append("novel_parent_lineage")
            else:
                bonus -= float(parent_overlap) * 3.0
                reasons.append("parent_overlap_penalty")
        return bonus, reasons

    def _shared_idea_history(self) -> Dict[str, Dict[str, Any]]:
        if not self.shared_idea_library_path.exists():
            return {}
        artifact = normalize_idea_library_artifact(json.loads(self.shared_idea_library_path.read_text()))
        return {row.get("label"): row for row in artifact.get("ranked_candidates", [])}

    def _shared_round_aware_history(self) -> Dict[str, Dict[str, Any]]:
        if not self.shared_round_aware_path.exists():
            return {}
        artifact = normalize_round_aware_artifact(json.loads(self.shared_round_aware_path.read_text()))
        rows: Dict[str, Dict[str, Any]] = {}
        for report in artifact.get("candidate_reports", []):
            rows[str(report.get("label"))] = {
                "verdict": report.get("recommendation", {}).get("verdict"),
                "reasons": report.get("recommendation", {}).get("reasons", []),
                "round2_worst_total_pnl_delta": report.get("round_summaries", {}).get("ROUND_2", {}).get("worst_total_pnl_delta"),
            }
        return rows

    def _shared_official_history(self) -> Dict[str, Dict[str, Any]]:
        rows: Dict[str, Dict[str, Any]] = {}
        for path in (DEFAULT_SHARED_OFFICIAL_PATTERN, DEFAULT_SHARED_OFFICIAL_CALIBRATION):
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            for item in data.get("official_known_cases", []) + data.get("known_cases", []):
                label = str(item.get("local_label") or item.get("label") or item.get("case_id") or "")
                if not label:
                    continue
                delta = item.get("official_delta_vs_anchor", {})
                rows[label] = {
                    "mean_profit_delta": delta.get("mean_profit_delta") or delta.get("mean_profit_delta_vs_anchor"),
                    "median_profit_delta": delta.get("median_profit_delta") or delta.get("median_profit_delta_vs_anchor"),
                    "q1_profit_delta": delta.get("q1_profit_delta") or delta.get("q1_like_profit_delta_vs_anchor"),
                    "mean_pepper_delta": delta.get("mean_pepper_delta"),
                    "family": item.get("family"),
                }
        return rows

    def _history_candidate_summary(
        self,
        label: Optional[str],
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not label:
            return {}
        if history_data is not None:
            history = dict(history_data.get("candidates", {}).get(str(label), {}))
        else:
            history = self.history_store.candidate_summary(str(label))
        if not history:
            return {}
        return {
            "candidate_fingerprint": history.get("candidate_fingerprint"),
            "semantic_fingerprint": history.get("semantic_fingerprint"),
            "clone_cluster_id": history.get("clone_cluster_id"),
            "lineage_key": history.get("lineage_key"),
            "recipe": history.get("recipe"),
            "parent_labels": history.get("parent_labels", []),
            "seen_count": history.get("seen_count", 0),
            "local_pass_count": history.get("local_pass_count", 0),
            "local_reject_count": history.get("local_reject_count", 0),
            "local_indistinguishable_count": history.get("local_indistinguishable_count", 0),
            "motif_panel_pass_count": history.get("motif_panel_pass_count", 0),
            "motif_panel_reject_count": history.get("motif_panel_reject_count", 0),
            "round_portable_count": history.get("round_portable_count", 0),
            "round_reject_count": history.get("round_reject_count", 0),
            "official_positive_count": history.get("official_positive_count", 0),
            "official_negative_count": history.get("official_negative_count", 0),
            "best_estimated_edge": history.get("best_estimated_edge"),
            "latest_promotion_decision": history.get("latest_promotion_decision"),
            "reason_counts": history.get("reason_counts", {}),
        }

    def _family_summary_from_history(self, kind: str, product_family: str, history_data: Dict[str, Any]) -> Dict[str, Any]:
        return dict(history_data.get("families", {}).get(f"{product_family}|{kind}", {}))

    def _quarantine_for_candidate_from_history(
        self,
        label: Optional[str],
        kind: str,
        product_family: str,
        history_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        label = label or ""
        candidate = history_data.get("candidates", {}).get(label, {})
        cluster = history_data.get("clone_clusters", {}).get(candidate.get("clone_cluster_id", ""), {})
        family = history_data.get("families", {}).get(f"{product_family}|{kind}", {})
        manual = history_data.get("manual_quarantines", {}).get("families", {})
        reasons: List[str] = []
        if (
            int(candidate.get("official_negative_count", 0)) > 0
            and int(candidate.get("official_positive_count", 0)) == 0
        ) or (
            int(candidate.get("local_reject_count", 0)) >= 2
            and int(candidate.get("round_reject_count", 0)) > 0
        ):
            reasons.append("candidate_negative_history")
        if (
            int(cluster.get("official_negative_count", 0)) > 0
            and int(cluster.get("official_positive_count", 0)) == 0
        ) or (
            int(cluster.get("local_reject_count", 0)) >= 2
            and int(cluster.get("round_reject_count", 0)) > 0
        ):
            reasons.append("clone_cluster_negative_history")
        if (
            int(family.get("official_negative_count", 0)) >= 2
            and int(family.get("official_positive_count", 0)) == 0
        ) or (
            int(family.get("local_reject_count", 0)) >= 3
            and int(family.get("round_reject_count", 0)) > 0
        ):
            reasons.append("family_negative_history")
        if manual.get(f"{product_family}|{kind}") or manual.get(f"{product_family}|*"):
            reasons.append("manual_family_quarantine")
        return {
            "blocked": bool(reasons),
            "reasons": reasons,
            "clone_cluster_id": candidate.get("clone_cluster_id"),
            "semantic_fingerprint": candidate.get("semantic_fingerprint"),
        }

    def _preferred_parent_labels(
        self,
        session: SessionState,
        mode: str,
        max_variants: Optional[int] = None,
    ) -> List[str]:
        focus_family = self._session_focus_family(session)
        canonical_snapshot = session.evidence_snapshots.get("canonical_frontier", {})
        preferred = list(canonical_snapshot.get("labels", [])) if isinstance(canonical_snapshot, dict) else []
        preferred.extend(
            self.history_store.canonical_frontier_labels(
                self.candidate_registry,
                focus_family=focus_family,
                limit=8,
            )
        )
        preferred.extend([
            candidate.label
            for candidate in session.candidate_frontier
            if candidate.metadata.get("promotion", {}).get("decision") in {"promote", "wait_official", "review", "hold"}
        ])
        for label in self.history_store.top_history_labels(self.candidate_registry, limit=12):
            if label not in preferred:
                preferred.append(label)
        preferred = self._order_parent_labels_by_generation_saturation(session, preferred)
        preferred = self._rank_parent_labels_by_pre_synthesis_coverage(
            session,
            preferred,
            mode=mode,
            max_variants=max_variants or max(2, min(6, session.max_candidates_per_batch)),
        )
        return default_parent_labels_for_mode(preferred, mode=mode, registry=self.candidate_registry)

    def _rank_parent_labels_by_pre_synthesis_coverage(
        self,
        session: SessionState,
        labels: List[str],
        *,
        mode: str,
        max_variants: int,
    ) -> List[str]:
        forecast = self._pre_synthesis_coverage_forecast(
            session,
            labels,
            mode=mode,
            max_variants=max_variants,
        )
        scores = {
            str(item.get("label")): float(item.get("score", 0.0) or 0.0)
            for item in forecast.get("parent_scores", [])
        }
        return sorted(
            labels,
            key=lambda label: (scores.get(label, 0.0), -labels.index(label)),
            reverse=True,
        )

    def _pre_synthesis_coverage_forecast(
        self,
        session: SessionState,
        labels: List[str],
        *,
        mode: str,
        max_variants: int,
        history_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        labels = self._dedupe([str(label) for label in labels if label in self.candidate_registry])
        history = history_data or self.history_store.load()
        historical_clusters = {
            str(row.get("clone_cluster_id"))
            for row in history.get("candidates", {}).values()
            if isinstance(row, dict) and row.get("clone_cluster_id") and int(row.get("seen_count", 0) or 0) > 0
        }
        saturation = self._generation_saturation_plan(
            session,
            batch_size=max(1, max_variants),
            focus_family=self._session_focus_family(session),
            history_data=history,
        )
        campaigns = self._next_alpha_campaigns(session, history_data=history)
        campaign_recipes = {
            str(recipe)
            for campaign in campaigns.get("campaigns", [])
            for recipe in campaign.get("preferred_recipes", [])
        }

        def possible_recipes(spec: CandidateSpec, metadata: Dict[str, Any]) -> List[str]:
            recipes: List[str] = []
            if mode in {"auto", "motif_only"}:
                recipes.append("motif_combo")
                if spec.product_family == "mixed":
                    recipes.append("mixed_motif_combo")
            if mode in {"auto", "structural_only"}:
                recipes.append("cross_product_blend" if spec.product_family == "mixed" else "family_isolate")
            if mode in {"auto", "ablation_only"}:
                recipes.extend(["leave_one_sleeve_out", "single_motif_ablation", "dependency_ablation"])
            if mode in {"auto", "numeric_only"}:
                recipes.append("numeric_mutation")
            if mode == "auto":
                if spec.product_family in {"pepper", "mixed"}:
                    recipes.append("pepper_carry_exit")
                    recipes.append("pepper_adverse_selection_exit")
                    recipes.append("pepper_inventory_carry_continuation")
                if spec.product_family in {"osmium", "mixed"}:
                    recipes.append("osmium_execution_first")
                    recipes.append("osmium_spread_state_taker_timing")
                    recipes.append("osmium_passive_to_taker_flip")
            existing_recipe = str(metadata.get("recipe") or spec.kind)
            if existing_recipe and existing_recipe not in recipes:
                recipes.append(existing_recipe)
            return self._dedupe(recipes)

        parent_scores: List[Dict[str, Any]] = []
        expected_cluster_keys: set[str] = set()
        for index, label in enumerate(labels):
            spec = self.candidate_registry[label]
            metadata = candidate_metadata_for_path(Path(spec.path))
            parent_cluster = str(metadata.get("clone_cluster_id") or self._history_candidate_summary(label, history).get("clone_cluster_id") or "")
            recipes = possible_recipes(spec, metadata)
            recipe_scores: Dict[str, float] = {}
            score = 0.0
            for recipe in recipes:
                recipe_profile = saturation.get("recipe_profiles", {}).get(recipe, {})
                family_profile = saturation.get("family_profiles", {}).get(spec.product_family, {})
                if recipe_profile.get("saturated"):
                    recipe_scores[recipe] = recipe_scores.get(recipe, 0.0) - 10.0
                    score -= 10.0
                elif recipe_profile.get("under_tested"):
                    recipe_scores[recipe] = recipe_scores.get(recipe, 0.0) + 8.0
                    score += 8.0
                if recipe in campaign_recipes:
                    recipe_scores[recipe] = recipe_scores.get(recipe, 0.0) + 12.0
                    score += 12.0
                cluster_key = f"{recipe}:{spec.product_family}:{parent_cluster or label}"
                expected_cluster_keys.add(cluster_key)
                if not parent_cluster or parent_cluster not in historical_clusters:
                    score += 3.0
            if parent_cluster and parent_cluster not in historical_clusters:
                score += 10.0
            if spec.source != "synthesized":
                score += 4.0
            if spec.product_family == self._session_focus_family(session):
                score += 3.0
            if family_profile := saturation.get("family_profiles", {}).get(spec.product_family, {}):
                if family_profile.get("saturated"):
                    score -= 6.0
                elif family_profile.get("under_tested"):
                    score += 6.0
            parent_scores.append(
                {
                    "label": label,
                    "rank_input_index": index,
                    "product_family": spec.product_family,
                    "source": spec.source,
                    "parent_clone_cluster_id": parent_cluster,
                    "possible_recipes": recipes,
                    "recipe_scores": recipe_scores,
                    "score": round(score, 3),
                }
            )
        parent_scores.sort(key=lambda item: (float(item.get("score", 0.0)), -int(item.get("rank_input_index", 0))), reverse=True)
        top = parent_scores[: max(1, min(len(parent_scores), max_variants * 2))]
        return {
            "planner_kind": "pre_synthesis_semantic_cluster_coverage",
            "mode": mode,
            "candidate_parent_count": len(labels),
            "max_variants": max_variants,
            "expected_distinct_cluster_count": min(max_variants, len(expected_cluster_keys)),
            "expected_cluster_key_count": len(expected_cluster_keys),
            "forecast_key_namespace": "recipe:family:parent_clone_cluster_or_label",
            "forecast_is_authoritative": False,
            "historical_distinct_cluster_count": len(historical_clusters),
            "best_parent_labels": [str(item.get("label")) for item in top],
            "parent_scores": top,
            "campaign_recipes": sorted(campaign_recipes),
        }

    def _realized_synthesis_cluster_coverage(
        self,
        variants: List[Dict[str, Any]],
        forecast: Dict[str, Any],
    ) -> Dict[str, Any]:
        clusters = {
            str(variant.get("clone_cluster_id"))
            for variant in variants
            if isinstance(variant, dict) and variant.get("clone_cluster_id")
        }
        semantic_fingerprints = {
            str(variant.get("semantic_fingerprint"))
            for variant in variants
            if isinstance(variant, dict) and variant.get("semantic_fingerprint")
        }
        expected = int(forecast.get("expected_distinct_cluster_count", 0) or 0) if isinstance(forecast, dict) else 0
        realized = len(clusters)
        return {
            "coverage_kind": "realized_synthesis_semantic_cluster_coverage",
            "variant_count": len(variants),
            "realized_distinct_cluster_count": realized,
            "realized_distinct_semantic_fingerprint_count": len(semantic_fingerprints),
            "forecast_expected_distinct_cluster_count": expected,
            "forecast_error": realized - expected,
            "forecast_overstated": expected > realized,
            "clone_cluster_ids": sorted(clusters),
        }

    def _order_parent_labels_by_generation_saturation(self, session: SessionState, labels: List[str]) -> List[str]:
        if not labels:
            return labels
        plan = self._generation_saturation_plan(
            session,
            batch_size=max(4, session.max_candidates_per_batch),
            focus_family=self._session_focus_family(session),
        )
        scored: List[tuple[float, int, str]] = []
        for index, label in enumerate(labels):
            spec = self.candidate_registry.get(label)
            if spec is None:
                scored.append((0.0, index, label))
                continue
            metadata = candidate_metadata_for_path(Path(spec.path))
            recipe = str(metadata.get("recipe") or spec.kind)
            family_profile = plan.get("family_profiles", {}).get(spec.product_family, {})
            recipe_profile = plan.get("recipe_profiles", {}).get(recipe, {})
            score = 0.0
            if family_profile.get("under_tested"):
                score += 8.0
            if recipe_profile.get("under_tested"):
                score += 10.0
            if family_profile.get("saturated"):
                score -= 8.0
            if recipe_profile.get("saturated"):
                score -= 10.0
            if spec.product_family == "mixed" and recipe in {"cross_product_blend", "structural_blend"} and plan.get("crowded_mixed_blend"):
                score -= 12.0
            scored.append((score, -index, label))
        return [label for _, _, label in sorted(scored, reverse=True)]

    def _canonical_frontier_snapshot(self, session: SessionState) -> Dict[str, Any]:
        focus_family = self._session_focus_family(session)
        labels = self.history_store.canonical_frontier_labels(
            self.candidate_registry,
            focus_family=focus_family,
            limit=max(4, session.max_candidates_per_batch),
        )
        labels = [
            label
            for label in labels
            if self._candidate_family_in_session_scope(
                session,
                label=label,
                kind=self.candidate_registry.get(label).kind if self.candidate_registry.get(label) else "",
                product_family=self.candidate_registry.get(label).product_family if self.candidate_registry.get(label) else self._infer_candidate_product_family(label),
            )
        ]
        promoted = [
            candidate.label
            for candidate in session.candidate_frontier
            if candidate.metadata.get("promotion", {}).get("decision") in {"promote", "wait_official"}
            and self._candidate_record_in_session_scope(session, candidate)
        ]
        ordered = self._dedupe(promoted + labels)
        return {
            "focus_family": focus_family,
            "labels": ordered,
            "promoted_labels": promoted,
            "updated_at": utc_now_iso(),
        }

    def _requested_exclude_labels(self, session: SessionState, payload: Dict[str, Any]) -> set[str]:
        labels = list(session.constraints.get("exclude_labels", [])) + list(payload.get("exclude_labels", []) or [])
        return {str(label) for label in labels if label}

    def _around_candidate_local_search_controls(self, anchor_label: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        adaptive = self.history_store.recommend_local_search_controls(
            anchor_label,
            self.candidate_registry,
            mode=str(payload.get("mode") or "auto"),
        )
        adaptive_controls = adaptive.get("controls", {}) if isinstance(adaptive, dict) else {}
        use_adaptive = payload.get("use_adaptive_controls")
        if use_adaptive is None:
            use_adaptive = bool(adaptive.get("auto_apply", True))
        default_radius = max(1, int(adaptive_controls.get("radius", 2) or 2))
        if payload.get("radius") is not None:
            radius = max(1, int(payload.get("radius") or default_radius))
        elif payload.get("parent_window") is not None:
            radius = max(1, int(payload.get("parent_window") or (default_radius + 1)) - 1)
        else:
            radius = default_radius
        descendant_bias = float(
            payload.get("descendant_bias", adaptive_controls.get("descendant_bias", 0.0) if use_adaptive else 0.0) or 0.0
        )
        radius_shape = str(
            payload.get("radius_shape", adaptive_controls.get("radius_shape", "flat") if use_adaptive else "flat") or "flat"
        ).strip().lower()
        if radius_shape not in {"flat", "linear", "steep"}:
            radius_shape = "flat"
        exclude_negative_neighbors = payload.get("exclude_negative_neighbors")
        if exclude_negative_neighbors is None:
            exclude_negative_neighbors = bool(
                adaptive_controls.get("exclude_negative_neighbors", False) if use_adaptive else False
            )
        controls = LocalSearchControls(
            radius=radius,
            descendant_bias=descendant_bias,
            radius_shape=radius_shape,
            exclude_negative_neighbors=bool(exclude_negative_neighbors),
        )
        return {
            "controls": controls,
            "adaptive": {
                **(adaptive if isinstance(adaptive, dict) else {}),
                "applied": bool(use_adaptive),
                "resolved_controls": asdict(controls),
            },
        }

    def _include_historical_controls(self, session: SessionState, payload: Dict[str, Any]) -> bool:
        raw_value = payload.get("include_historical_controls")
        if raw_value is None:
            raw_value = session.constraints.get("include_historical_controls")
        return bool(raw_value)

    def _session_focus_family(self, session: SessionState) -> str:
        explicit_focus = session.constraints.get("focus_family")
        if explicit_focus:
            return str(explicit_focus)
        if self._is_round4_session(session):
            return "round4"
        if self._is_round3_session(session):
            return "round3"
        if self._is_round5_session(session):
            return "round5"
        objective = session.objective.lower()
        if "pepper" in objective:
            return "pepper"
        if "osmium" in objective:
            return "osmium"
        if session.products == ["INTARIAN_PEPPER_ROOT"]:
            return "pepper"
        if session.products == ["ASH_COATED_OSMIUM"]:
            return "osmium"
        return "mixed"

    def _candidate_record_in_session_scope(self, session: SessionState, candidate: CandidateRecord) -> bool:
        metadata = candidate.metadata if isinstance(candidate.metadata, dict) else {}
        family = str(metadata.get("product_family") or metadata.get("family") or self._infer_candidate_product_family(candidate.label))
        return self._candidate_family_in_session_scope(
            session,
            label=candidate.label,
            kind=candidate.kind,
            product_family=family,
        )

    def _candidate_family_in_session_scope(
        self,
        session: SessionState,
        *,
        label: str,
        kind: str,
        product_family: str,
    ) -> bool:
        round_name = self._dataset_scope_round(session)
        if round_name == "ROUND_3":
            return product_family == "round3" or (label == "anchor_reference" and kind == "reference")
        if round_name == "ROUND_4":
            return product_family == "round4" or (label == "anchor_reference" and kind == "reference")
        if round_name == "ROUND_5":
            return product_family == "round5" or (label == "anchor_reference" and kind == "reference")
        return product_family not in {"round3", "round4", "round5"}

    def _is_round3_session(self, session: SessionState) -> bool:
        try:
            round_name = self._dataset_scope_round(session)
            if round_name == "ROUND_3":
                return True
            if round_name == "ROUND_4":
                return False
        except ValueError:
            raise
        round3_products = {
            "HYDROGEL_PACK",
            "VELVETFRUIT_EXTRACT",
            "VEV_4000",
            "VEV_4500",
            "VEV_5000",
            "VEV_5100",
            "VEV_5200",
            "VEV_5300",
            "VEV_5400",
            "VEV_5500",
            "VEV_6000",
            "VEV_6500",
        }
        return any(str(product) in round3_products for product in session.products)

    def _is_round4_session(self, session: SessionState) -> bool:
        try:
            if self._dataset_scope_round(session) == "ROUND_4":
                return True
        except ValueError:
            raise
        return False

    def _is_round5_session(self, session: SessionState) -> bool:
        try:
            if self._dataset_scope_round(session) == "ROUND_5":
                return True
        except ValueError:
            raise
        return False

    def _resolve_candidate(
        self,
        session: SessionState,
        candidate_id: Optional[str],
        candidate_label: Optional[str],
    ) -> Optional[CandidateRecord]:
        if candidate_id:
            return self.store.frontier_by_id(session).get(candidate_id)
        if candidate_label:
            for candidate in session.candidate_frontier:
                if candidate.label == candidate_label:
                    return candidate
        return None

    def _refresh_candidate_registry_for_session(self, session: Optional[SessionState]) -> Dict[str, CandidateSpec]:
        merged: Dict[str, CandidateSpec] = dict(self.candidate_registry)
        fresh_registry = load_candidate_registry()
        merged.update(fresh_registry)
        if session is not None:
            for candidate in session.candidate_frontier:
                label = str(candidate.label or "").strip()
                path_text = str(candidate.candidate_path or "").strip()
                if not label or not path_text:
                    continue
                path = Path(path_text)
                if not path.exists() or not path.is_file():
                    continue
                metadata = candidate_metadata_for_path(path)
                product_family = str(
                    metadata.get("product_family")
                    or metadata.get("family")
                    or self._infer_candidate_product_family(label)
                )
                merged[label] = CandidateSpec(
                    label=label,
                    path=str(path),
                    thesis=str(metadata.get("thesis") or candidate.hypothesis or candidate.name or label),
                    kind=str(metadata.get("kind") or candidate.kind or "candidate"),
                    product_family=product_family,
                    source=str(metadata.get("source") or "session_frontier"),
                )
        self.candidate_registry = merged
        return merged

    def _summary_delta(
        self,
        summary: Dict[str, Any],
        baseline_summary: Optional[Dict[str, Any]],
        key: str,
    ) -> Optional[float]:
        if baseline_summary is None:
            return None
        return float(summary.get(key, 0.0)) - float(baseline_summary.get(key, 0.0))

    def _infer_candidate_product_family(self, label: Optional[str]) -> str:
        if not label:
            return "mixed"
        spec = self.candidate_registry.get(label)
        if spec is not None:
            return spec.product_family
        lowered = label.lower()
        if label.startswith("round4_") or "round4" in lowered:
            return "round4"
        if label.startswith("round3_") or "round3" in lowered or "hydrogel" in lowered or "velvet" in lowered or "vev_" in lowered:
            return "round3"
        if "pepper" in lowered:
            return "pepper"
        if "osmium" in lowered:
            return "osmium"
        return "mixed"

    def _numeric_baseline_ids(self, session: SessionState) -> List[str]:
        return [item for item in session.baseline_ids if str(item).isdigit()]

    def _round_aware_seeds(self, session: SessionState) -> int:
        configured = session.constraints.get("round_aware_seeds")
        if configured is not None:
            return max(1, int(configured))
        if session.constraints.get("max_runtime_ms") and int(session.constraints["max_runtime_ms"]) <= 120000:
            return 1
        return 2

    def _round_aware_budget_seconds(self, session: SessionState) -> float:
        if session.constraints.get("max_runtime_ms"):
            return max(60.0, min(300.0, float(session.constraints["max_runtime_ms"]) / 1000.0))
        return 180.0

    def _refresh_official_promotion_calibration(self, mode: str) -> Dict[str, Any]:
        if mode == "reload":
            calibration = load_official_promotion_calibration()
        elif mode == "rebuild":
            calibration = save_official_promotion_calibration()
        else:
            raise ValueError(f"Unsupported calibration refresh mode: {mode}")
        self.official_promotion_calibration = calibration
        return calibration

    def _normalize_session_role(self, value: Any) -> str:
        role = str(value or "mixed").strip().lower()
        if role not in {"mixed", "generator", "evaluation"}:
            raise ValueError(f"Unsupported session_role: {value}")
        return role

    def _dataset_scope_round(self, session: SessionState) -> Optional[str]:
        raw_value = session.dataset_scope.get("round")
        if raw_value in (None, ""):
            return None
        token = str(raw_value).strip().upper()
        if token in {"1", "ROUND1"}:
            token = "ROUND_1"
        elif token in {"2", "ROUND2"}:
            token = "ROUND_2"
        elif token in {"3", "ROUND3"}:
            token = "ROUND_3"
        elif token in {"4", "ROUND4"}:
            token = "ROUND_4"
        elif token in {"5", "ROUND5"}:
            token = "ROUND_5"
        if token not in DEFAULT_ROUND_ROOTS:
            raise ValueError(f"Unsupported dataset_scope.round: {raw_value}")
        return token

    def _normalize_day_list(self, days: Any) -> List[str]:
        days = days or []
        ordered: List[str] = []
        for item in days:
            value = str(item).strip()
            if value and value not in ordered:
                ordered.append(value)
        return ordered

    def _dataset_scope_discovery_days(self, session: SessionState) -> List[str]:
        return self._normalize_day_list(session.dataset_scope.get("discovery_days") or session.dataset_scope.get("days"))

    def _dataset_scope_holdout_days(self, session: SessionState) -> List[str]:
        return self._normalize_day_list(session.dataset_scope.get("holdout_days"))

    def _dataset_scope_days(self, session: SessionState) -> List[str]:
        return self._dataset_scope_discovery_days(session)

    def _idea_library_prices_root(self, session: SessionState) -> Path:
        selected_round = self._dataset_scope_round(session)
        if selected_round is None:
            return DEFAULT_PRICES_ROOT
        return DEFAULT_ROUND_ROOTS[selected_round]

    def _can_use_shared_idea_artifact(self, session: SessionState) -> bool:
        if session.session_role == "generator":
            return False
        return not bool(session.dataset_scope)

    def _frontier_source(self, session: SessionState) -> str:
        snapshot = session.evidence_snapshots.get("idea_library", {})
        if snapshot:
            freshness = self._refresh_snapshot_artifacts(session, "idea_library")
            if freshness.get("status") in {"missing", "stale"}:
                return "stale_evidence"
            return str(snapshot.get("freshness") or self._freshness_from_source(snapshot.get("source")) or "none")
        metrics = session.evidence_snapshots.get("session_metrics", {})
        latest = str(metrics.get("latest_eval_source") or "").strip()
        if latest:
            return latest
        return "none"

    def _freshness_from_source(self, source: Any) -> str:
        lowered = str(source or "").strip().lower()
        if not lowered:
            return "none"
        if lowered.startswith("shared"):
            return "shared_bootstrap"
        if lowered.startswith("fresh"):
            return "fresh_evaluation"
        return lowered

    def _stamp_snapshot_artifacts(
        self,
        session: SessionState,
        snapshot_key: str,
        artifact_paths: Dict[str, str],
        artifact_type: str,
        source: str,
        validation_baseline: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        snapshot = session.evidence_snapshots.setdefault(snapshot_key, {})
        snapshot["artifact_paths"] = dict(artifact_paths)
        snapshot["artifact_type"] = artifact_type
        snapshot["artifact_source"] = source
        snapshot["artifact_validation_baseline"] = validation_baseline or self._validation_baseline_for_paths(artifact_paths)
        return self._refresh_snapshot_artifacts(session, snapshot_key)

    def _refresh_snapshot_artifacts(
        self,
        session: SessionState,
        snapshot_key: str,
        previous_validation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        snapshot = session.evidence_snapshots.get(snapshot_key, {})
        artifact_paths = snapshot.get("artifact_paths", {})
        if not isinstance(artifact_paths, dict) or not artifact_paths:
            return {}
        baseline = previous_validation
        if baseline is None:
            baseline = snapshot.get("artifact_validation_baseline", {})
        current_validation: Dict[str, Dict[str, Any]] = {}
        for name, raw_path in artifact_paths.items():
            prior = baseline.get(name) if isinstance(baseline, dict) else None
            current_validation[name] = self._artifact_validation(Path(str(raw_path)), prior)
        status = "fresh"
        if any(not item.get("exists") for item in current_validation.values()):
            status = "missing"
        elif any(item.get("changed_since_last_validation") for item in current_validation.values()):
            status = "stale"
        snapshot["artifact_validation"] = current_validation
        snapshot["artifact_freshness"] = {
            "status": status,
            "path_count": len(current_validation),
            "missing_count": sum(1 for item in current_validation.values() if not item.get("exists")),
            "changed_count": sum(1 for item in current_validation.values() if item.get("changed_since_last_validation")),
            "baseline_missing_count": sum(
                1 for item in current_validation.values() if item.get("validation_state") == "baseline_missing"
            ),
            "validation_state_counts": {
                key: sum(1 for item in current_validation.values() if item.get("validation_state") == key)
                for key in ("valid", "baseline_missing", "changed", "missing")
            },
        }
        return dict(snapshot["artifact_freshness"])

    def _record_idea_library_metrics(
        self,
        session: SessionState,
        artifact: Dict[str, Any],
        artifact_path: str,
        source: str,
    ) -> None:
        ranked_labels = [
            str(row.get("label"))
            for row in artifact.get("ranked_candidates", [])
            if row.get("label")
        ]
        aborted_labels = [str(label) for label in artifact.get("aborted_candidates", []) if label]
        selected_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("selected_candidates", [])
            if label
        ]
        if not selected_labels:
            selected_labels = self._dedupe(ranked_labels + aborted_labels)
        snapshot = session.evidence_snapshots.setdefault("idea_library", {})
        snapshot.update(
            {
                "artifact_paths": {"idea_library_summary": artifact_path},
                "source": source,
                "freshness": self._freshness_from_source(source),
                "gate": "shortlist_gate",
                "dataset_scope": dict(session.dataset_scope),
                "selected_candidates": selected_labels,
                "tested_labels": self._dedupe(ranked_labels + aborted_labels),
                "tested_candidate_count": len(self._dedupe(ranked_labels + aborted_labels)),
                "selected_tested_count": len(selected_labels),
                "completed_report_count": len(ranked_labels),
                "counts": {
                    "attempted": len(selected_labels),
                    "selected_tested_count": len(selected_labels),
                    "completed": len(ranked_labels),
                    "completed_report_count": len(ranked_labels),
                    "aborted_for_budget": len(aborted_labels),
                    "portable_upgrade": 0,
                },
            }
        )

    def _record_round_aware_metrics(
        self,
        session: SessionState,
        artifact: Dict[str, Any],
        artifact_path: str,
        source: str,
    ) -> None:
        report_labels = [
            str(report.get("label"))
            for report in artifact.get("candidate_reports", [])
            if report.get("label")
        ]
        aborted_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("aborted_candidates", [])
            if label
        ]
        selected_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("selected_candidates", [])
            if label
        ]
        if not selected_labels:
            selected_labels = self._dedupe(report_labels + aborted_labels)
        summary = summarize_round_aware(artifact)
        snapshot = session.evidence_snapshots.setdefault("round_aware", {})
        snapshot.update(
            {
                "artifact_paths": {"round_aware_lane_approval": artifact_path},
                "source": source,
                "freshness": self._freshness_from_source(source),
                "gate": "bulk_gate",
                "dataset_scope": dict(session.dataset_scope),
                "selected_candidates": selected_labels,
                "tested_labels": self._dedupe(report_labels + aborted_labels),
                "tested_candidate_count": len(self._dedupe(report_labels + aborted_labels)),
                "selected_tested_count": len(selected_labels),
                "completed_report_count": len(report_labels),
                "counts": {
                    "attempted": len(selected_labels),
                    "selected_tested_count": len(selected_labels),
                    "completed": len(report_labels),
                    "completed_report_count": len(report_labels),
                    "aborted_for_budget": len(aborted_labels),
                    "portable_upgrade": int(summary.get("verdict_counts", {}).get("portable_upgrade", 0)),
                },
            }
        )

    def _replay_metrics_row_key(self, row: Dict[str, Any]) -> str:
        artifact_path = str(row.get("artifact_path") or "")
        if artifact_path:
            return artifact_path
        return "|".join(
            [
                str(row.get("batch_kind") or ""),
                str(row.get("batch_id") or ""),
                str(row.get("replay_fingerprint") or ""),
            ]
        )

    def _replay_metrics_row_from_snapshot(
        self,
        snapshot: Dict[str, Any],
        *,
        batch_kind: str,
    ) -> Dict[str, Any]:
        candidate_labels = [str(label) for label in snapshot.get("candidate_labels", []) if label]
        if not candidate_labels and snapshot.get("candidate_label"):
            candidate_labels = [str(snapshot.get("candidate_label"))]
        status = str(snapshot.get("status") or "completed")
        completed_raw = snapshot.get("completed_candidate_labels")
        if isinstance(completed_raw, list):
            completed_labels = [str(label) for label in completed_raw if label]
        elif status == "running":
            completed_labels = []
        else:
            completed_labels = list(candidate_labels)
        gate = snapshot.get("gate", {}) if isinstance(snapshot.get("gate"), dict) else {}
        pass_count = int(snapshot.get("pass_count", 1 if bool(gate.get("pass")) else 0) or 0)
        metric_summaries = [
            item
            for item in snapshot.get("candidate_metric_summaries", [])
            if isinstance(item, dict) and item.get("candidate_label")
        ]
        pass_labels = [
            str(item.get("candidate_label"))
            for item in metric_summaries
            if item.get("pass") is True and item.get("hard_safety_pass") is not False
        ]
        fail_labels = [
            str(item.get("candidate_label"))
            for item in metric_summaries
            if item.get("pass") is False or item.get("hard_safety_pass") is False
        ]
        return {
            "batch_kind": batch_kind,
            "batch_id": snapshot.get("batch_id"),
            "status": status,
            "artifact_path": str(snapshot.get("artifact_path") or ""),
            "candidate_labels": candidate_labels,
            "completed_candidate_labels": completed_labels,
            "candidate_count": int(snapshot.get("candidate_count", len(candidate_labels)) or 0),
            "completed_candidate_count": int(
                snapshot.get("completed_candidate_count", len(completed_labels)) or 0
            ),
            "pass_count": pass_count,
            "replay_gate_pass_labels": self._dedupe(pass_labels),
            "replay_gate_fail_labels": self._dedupe(fail_labels),
            "candidate_metric_summaries_by_label": {
                str(item.get("candidate_label")): item
                for item in metric_summaries
                if item.get("candidate_label")
            },
            "response_mode": snapshot.get("response_mode"),
            "replay_fingerprint": snapshot.get("replay_fingerprint"),
            "generated_at": str(snapshot.get("generated_at") or ""),
            "updated_at": str(snapshot.get("updated_at") or snapshot.get("generated_at") or ""),
            "summary": snapshot.get("summary"),
        }

    def _upsert_replay_metrics_index(self, session: SessionState, row: Dict[str, Any]) -> None:
        index = session.evidence_snapshots.get("replay_metrics_index", {})
        existing_rows = list(index.get("rows", [])) if isinstance(index, dict) else []
        rows_by_key = {
            self._replay_metrics_row_key(existing): dict(existing)
            for existing in existing_rows
            if isinstance(existing, dict)
        }
        rows_by_key[self._replay_metrics_row_key(row)] = dict(row)
        rows = list(rows_by_key.values())
        rows.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("generated_at") or ""),
                str(item.get("generated_at") or ""),
                str(item.get("artifact_path") or ""),
            )
        )
        labels = {
            str(label)
            for item in rows
            for label in (
                item.get("completed_candidate_labels")
                if isinstance(item.get("completed_candidate_labels"), list)
                else item.get("candidate_labels", [])
            )
            if label
        }
        round3_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round3_replay_candidate_sweep"]
        round4_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round4_replay_candidate_sweep"]
        round5_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round5_replay_candidate_sweep"]
        latest = rows[-1] if rows else {}
        session.evidence_snapshots["replay_metrics_index"] = {
            "index_kind": "replay_metrics_index_v1",
            "updated_at": utc_now_iso(),
            "evaluated_unique_replay_labels": sorted(labels),
            "evaluated_unique_replay_label_count": len(labels),
            "replay_sweep_count": len(round3_sweeps) + len(round4_sweeps) + len(round5_sweeps),
            "round3_replay_sweep_count": len(round3_sweeps),
            "round4_replay_sweep_count": len(round4_sweeps),
            "round5_replay_sweep_count": len(round5_sweeps),
            "latest": latest,
            "rows": rows,
        }

    def _session_replay_only_metrics(self, session: SessionState) -> Dict[str, Any]:
        rows_by_key: Dict[str, Dict[str, Any]] = {}
        index = session.evidence_snapshots.get("replay_metrics_index", {})
        if isinstance(index, dict):
            for row in index.get("rows", []):
                if isinstance(row, dict):
                    rows_by_key[self._replay_metrics_row_key(row)] = dict(row)
        for snapshot_key, batch_kind in (
            ("round3_replay_candidates", "round3_replay_candidate_sweep"),
            ("round4_replay_candidates", "round4_replay_candidate_sweep"),
            ("round5_replay_candidates", "round5_replay_candidate_sweep"),
            ("round3_replay_batch", "round3_replay_batch"),
            ("round4_replay_batch", "round4_replay_batch"),
            ("round5_replay_batch", "round5_replay_batch"),
        ):
            snapshot = session.evidence_snapshots.get(snapshot_key, {})
            if isinstance(snapshot, dict) and snapshot:
                row = self._replay_metrics_row_from_snapshot(snapshot, batch_kind=batch_kind)
                rows_by_key[self._replay_metrics_row_key(row)] = row
        rows = list(rows_by_key.values())
        rows.sort(
            key=lambda item: (
                str(item.get("updated_at") or item.get("generated_at") or ""),
                str(item.get("generated_at") or ""),
                str(item.get("artifact_path") or ""),
            )
        )
        labels = {
            str(label)
            for row in rows
            for label in (
                row.get("completed_candidate_labels")
                if isinstance(row.get("completed_candidate_labels"), list)
                else row.get("candidate_labels", [])
            )
            if label
        }
        latest = rows[-1] if rows else {}
        round3_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round3_replay_candidate_sweep"]
        round4_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round4_replay_candidate_sweep"]
        round5_sweeps = [row for row in rows if str(row.get("batch_kind") or "") == "round5_replay_candidate_sweep"]
        return {
            "metrics_source": "manifest_replay_metrics_index",
            "full_sweep_json_scan": False,
            "evaluated_unique_replay_labels": sorted(labels),
            "evaluated_unique_replay_label_count": len(labels),
            "replay_sweep_count": len(round3_sweeps) + len(round4_sweeps) + len(round5_sweeps),
            "round3_replay_sweep_count": len(round3_sweeps),
            "round4_replay_sweep_count": len(round4_sweeps),
            "round5_replay_sweep_count": len(round5_sweeps),
            "latest_candidate_count": int(latest.get("candidate_count", 0) or 0),
            "latest_completed_candidate_count": int(latest.get("completed_candidate_count", 0) or 0),
            "latest_pass_count": int(latest.get("pass_count", 0) or 0),
            "latest_response_mode": latest.get("response_mode"),
            "latest_batch_kind": latest.get("batch_kind"),
            "latest_status": latest.get("status"),
            "latest_artifact_path": latest.get("artifact_path"),
            "latest_replay_fingerprint": latest.get("replay_fingerprint"),
            "rows": rows,
        }

    def _update_session_metrics(self, session: SessionState) -> None:
        previous_metrics = session.evidence_snapshots.get("session_metrics", {})
        previous_validation = (
            previous_metrics.get("artifact_validation") if isinstance(previous_metrics, dict) else {}
        )
        snapshot_freshness = {
            key: self._refresh_snapshot_artifacts(session, key)
            for key in (
                "idea_library",
                "round_aware",
                "official_batch",
                "motif_activation_panel",
                "unexplained_outcomes",
                "round3_context",
                "round3_official_logs",
                "round3_replay_candidates",
                "round3_replay_batch",
                "round4_counterparty_context",
                "round4_replay_candidates",
                "round4_replay_batch",
                "round5_replay_candidates",
                "round5_replay_batch",
                "algorithm_autoresearch_experiments",
            )
            if session.evidence_snapshots.get(key)
        }
        generated_unique_labels = sorted(
            {
                str(label)
                for batch in session.generated_batches
                for label in list(batch.get("candidate_labels", []))
                + [
                    proposal.get("label")
                    for proposal in batch.get("proposals", [])
                    if isinstance(proposal, dict) and proposal.get("label")
                ]
                if label
            }
        )
        fresh_tested_unique_labels: set[str] = set()
        all_sources_tested_unique_labels: set[str] = set()
        loop_runs: List[Dict[str, Any]] = []
        fresh_loop_runs: List[Dict[str, Any]] = []
        total_keys = ("attempted", "selected_tested_count", "completed", "completed_report_count", "aborted_for_budget", "portable_upgrade")
        cumulative_idea_totals = {key: 0 for key in total_keys}
        cumulative_round_totals = {key: 0 for key in total_keys}
        fresh_idea_totals = {key: 0 for key in total_keys}
        fresh_round_totals = {key: 0 for key in total_keys}
        artifact_validation: Dict[str, Dict[str, Any]] = {}
        stale_runs: List[Dict[str, Any]] = []
        duplicate_fingerprints: set[str] = set()
        seen_eval_fingerprints: set[str] = set()
        cache_hit_count = 0
        cache_status_counts = {"hit": 0, "miss": 0, "none": 0}
        validation_state_counts = {"valid": 0, "baseline_missing": 0, "changed": 0, "missing": 0}

        for experiment in session.experiments:
            run_metrics = self._artifact_metrics_from_experiment(
                experiment,
                previous_validation.get(experiment.experiment_id) if isinstance(previous_validation, dict) else None,
            )
            if run_metrics is None:
                continue
            artifact_validation[experiment.experiment_id] = dict(run_metrics.get("artifact_validation", {}))
            tested_labels = list(run_metrics.get("tested_labels", []))
            fingerprint = str(run_metrics.get("fingerprint") or experiment.fingerprint)
            duplicate_run = bool(fingerprint and fingerprint in seen_eval_fingerprints)
            run_public = {
                key: value
                for key, value in run_metrics.items()
                if key not in {"tested_labels", "artifact_validation"}
            }
            run_public["duplicate_fingerprint"] = duplicate_run
            if run_metrics.get("cache_hit"):
                cache_hit_count += 1
            cache_status = str(run_metrics.get("cache_status") or "none")
            if cache_status not in cache_status_counts:
                cache_status_counts[cache_status] = 0
            cache_status_counts[cache_status] += 1
            validation_state = str(run_metrics.get("validation_state") or "baseline_missing")
            if validation_state not in validation_state_counts:
                validation_state_counts[validation_state] = 0
            validation_state_counts[validation_state] += 1
            loop_runs.append(run_public)
            if duplicate_run:
                duplicate_fingerprints.add(fingerprint)
            if not run_metrics.get("artifact_valid", False) or duplicate_run:
                stale_runs.append(run_public)
                continue
            if fingerprint:
                seen_eval_fingerprints.add(fingerprint)
            all_sources_tested_unique_labels.update(tested_labels)
            cumulative_totals = cumulative_idea_totals if run_metrics["artifact_type"] == "idea_library" else cumulative_round_totals
            for key in cumulative_totals:
                cumulative_totals[key] += int(run_metrics.get(key, 0))
            if run_metrics.get("source") in {"fresh_evaluation", "exact_cache_reuse"}:
                fresh_tested_unique_labels.update(tested_labels)
                fresh_loop_runs.append(run_public)
                fresh_totals = fresh_idea_totals if run_metrics["artifact_type"] == "idea_library" else fresh_round_totals
                for key in fresh_totals:
                    fresh_totals[key] += int(run_metrics.get(key, 0))

        valid_loop_runs = [run for run in loop_runs if not run.get("duplicate_fingerprint") and run.get("artifact_valid", False)]
        latest_run = valid_loop_runs[-1] if valid_loop_runs else (loop_runs[-1] if loop_runs else None)
        latest_fresh_run = fresh_loop_runs[-1] if fresh_loop_runs else None
        replay_metrics = self._session_replay_only_metrics(session)
        replay_artifact_paths = self._session_managed_replay_artifact_paths(session, replay_metrics)
        claim_ready_flags = {
            "generated_proof": len(generated_unique_labels) > 0,
            "evaluated_proof": len(fresh_tested_unique_labels) > 0,
            "fresh_source": len(fresh_tested_unique_labels) > 0,
            "merged_or_final_attach": bool(self._session_managed_artifact_paths(session)),
            "validated_evidence": not stale_runs and bool(seen_eval_fingerprints),
        }
        replay_claim_ready_flags = {
            "generated_proof": len(generated_unique_labels) > 0,
            "replay_evaluated_proof": bool(replay_metrics.get("evaluated_unique_replay_label_count")),
            "managed_replay_artifact": bool(replay_artifact_paths),
            "legacy_reports_not_required": True,
        }
        canonical_frontier = session.evidence_snapshots.get("canonical_frontier") or self._canonical_frontier_snapshot(session)
        adaptive_local_search_summary = self.history_store.local_search_telemetry_summary()
        session.evidence_snapshots["session_metrics"] = {
            "session_role": session.session_role,
            "dataset_scope": dict(session.dataset_scope),
            "generated_unique_count": len(generated_unique_labels),
            "generated_unique_labels": generated_unique_labels,
            "tested_unique_count": len(fresh_tested_unique_labels),
            "tested_unique_labels": sorted(fresh_tested_unique_labels),
            "tested_unique_count_source": "fresh_evaluation_only",
            "all_sources_tested_unique_count": len(all_sources_tested_unique_labels),
            "all_sources_tested_unique_labels": sorted(all_sources_tested_unique_labels),
            "replay": replay_metrics,
            "evaluated_unique_replay_labels": replay_metrics.get("evaluated_unique_replay_labels", []),
            "evaluated_unique_replay_label_count": int(replay_metrics.get("evaluated_unique_replay_label_count", 0) or 0),
            "replay_sweep_count": int(replay_metrics.get("replay_sweep_count", 0) or 0),
            "replay_evaluated_proof": bool(replay_metrics.get("evaluated_unique_replay_label_count")),
            "idea_library": fresh_idea_totals,
            "round_aware": fresh_round_totals,
            "evaluation_totals": {
                key: fresh_idea_totals[key] + fresh_round_totals[key]
                for key in fresh_idea_totals
            },
            "cumulative_idea_library": cumulative_idea_totals,
            "cumulative_round_aware": cumulative_round_totals,
            "cumulative_evaluation_totals": {
                key: cumulative_idea_totals[key] + cumulative_round_totals[key]
                for key in cumulative_idea_totals
            },
            "latest_eval_source": latest_run.get("source") if latest_run else "none",
            "latest_gate": latest_run.get("gate") if latest_run else None,
            "latest_run": latest_run,
            "latest_fresh_run": latest_fresh_run,
            "claim_ready_flags": claim_ready_flags,
            "claim_ready": all(claim_ready_flags.values()),
            "replay_claim_ready_flags": replay_claim_ready_flags,
            "replay_claim_ready": all(replay_claim_ready_flags.values()),
            "managed_replay_artifact_paths": replay_artifact_paths,
            "fresh_loop_runs": fresh_loop_runs,
            "loop_runs": loop_runs,
            "artifact_validation": artifact_validation,
            "snapshot_freshness": snapshot_freshness,
            "stale_evidence_count": len(stale_runs),
            "stale_evidence_runs": stale_runs,
            "duplicate_evaluation_fingerprint_count": len(duplicate_fingerprints),
            "cache_hit_count": cache_hit_count,
            "cache_summary": {
                "hit_count": cache_hit_count,
                "status_counts": cache_status_counts,
            },
            "validation_summary": {
                "state_counts": validation_state_counts,
                "baseline_missing_count": int(validation_state_counts.get("baseline_missing", 0)),
            },
            "adaptive_local_search_summary": adaptive_local_search_summary,
            "canonical_frontier": canonical_frontier,
            "manual_quarantined_family_count": len(session.constraints.get("manual_quarantined_families", [])),
        }
        session.evidence_snapshots["session_metrics"]["_metrics_cache_key"] = self._session_metrics_cache_key(session)

    def _session_managed_artifact_paths(self, session: SessionState) -> List[str]:
        managed_root = self.store.artifact_dir(session.session_id).resolve()
        managed_paths: List[str] = []
        for experiment in session.experiments:
            for raw_path in experiment.artifact_paths.values():
                path = Path(str(raw_path))
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if not resolved.exists():
                    continue
                try:
                    resolved.relative_to(managed_root)
                except ValueError:
                    continue
                managed_paths.append(str(resolved))
        return self._dedupe(managed_paths)

    def _session_managed_replay_artifact_paths(
        self,
        session: SessionState,
        replay_metrics: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        managed_root = self.store.artifact_dir(session.session_id).resolve()
        raw_paths: List[str] = []
        for key in (
            "round3_replay_candidates",
            "round4_replay_candidates",
            "round5_replay_candidates",
            "round3_replay_batch",
            "round4_replay_batch",
            "round5_replay_batch",
        ):
            snapshot = session.evidence_snapshots.get(key, {})
            if isinstance(snapshot, dict) and snapshot.get("artifact_path"):
                raw_paths.append(str(snapshot.get("artifact_path")))
        metrics = replay_metrics or self._session_replay_only_metrics(session)
        for row in metrics.get("rows", []) if isinstance(metrics, dict) else []:
            if isinstance(row, dict) and row.get("artifact_path"):
                raw_paths.append(str(row.get("artifact_path")))
        managed_paths: List[str] = []
        for raw_path in raw_paths:
            path = Path(raw_path)
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if not resolved.exists():
                continue
            try:
                resolved.relative_to(managed_root)
            except ValueError:
                continue
            managed_paths.append(str(resolved))
        return self._dedupe(managed_paths)

    def _artifact_metrics_from_experiment(
        self,
        experiment: ExperimentRecord,
        previous_validation: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if experiment.experiment_kind not in {
            "idea_library_refresh",
            "idea_library_attach",
            "round_aware_lane_approval",
            "round_aware_attach",
        }:
            return None

        artifact_path = self._artifact_path_for_experiment(experiment)
        baseline = experiment.validation_baseline if isinstance(experiment.validation_baseline, dict) and experiment.validation_baseline else previous_validation
        artifact_baseline = None
        if isinstance(baseline, dict):
            if "artifact" in baseline and isinstance(baseline.get("artifact"), dict):
                artifact_baseline = baseline.get("artifact")
            elif "idea_library_summary" in baseline or "round_aware_lane_approval" in baseline:
                artifact_baseline = next(iter(baseline.values()), None)
            else:
                artifact_baseline = baseline
        validation = self._artifact_validation(artifact_path, artifact_baseline)
        cache_metadata = experiment.cache_metadata if isinstance(experiment.cache_metadata, dict) else {}
        validation_state = str(validation.get("validation_state") or "baseline_missing")
        artifact_valid = bool(validation.get("exists")) and validation_state not in {"changed", "missing"}
        if artifact_path is None or not artifact_path.exists():
            return {
                "experiment_id": experiment.experiment_id,
                "artifact_type": "idea_library" if "idea_library" in experiment.experiment_kind else "round_aware",
                "gate": "shortlist_gate" if "idea_library" in experiment.experiment_kind else "bulk_gate",
                "source": self._source_for_experiment(experiment),
                "attempted": 0,
                "selected_tested_count": 0,
                "completed": 0,
                "completed_report_count": 0,
                "aborted_for_budget": 0,
                "portable_upgrade": 0,
                "tested_count": 0,
                "tested_labels": [],
                "artifact_valid": False,
                "artifact_validation": validation,
                "fingerprint": experiment.fingerprint,
                "cache_hit": bool(cache_metadata.get("cache_hit")),
                "cache_status": str(cache_metadata.get("status") or "none"),
                "cache_key": cache_metadata.get("cache_key"),
                "validation_state": validation_state,
            }
        payload = json.loads(artifact_path.read_text())
        if experiment.experiment_kind in {"idea_library_refresh", "idea_library_attach"}:
            artifact = normalize_idea_library_artifact(payload)
            ranked_labels = [
                str(row.get("label"))
                for row in artifact.get("ranked_candidates", [])
                if row.get("label")
            ]
            aborted_labels = [str(label) for label in artifact.get("aborted_candidates", []) if label]
            selected_labels = [
                str(label)
                for label in artifact.get("metadata", {}).get("selected_candidates", [])
                if label
            ]
            if not selected_labels:
                selected_labels = self._dedupe(ranked_labels + aborted_labels)
            return {
                "experiment_id": experiment.experiment_id,
                "artifact_type": "idea_library",
                "gate": "shortlist_gate",
                "source": self._source_for_experiment(experiment),
                "attempted": len(selected_labels),
                "selected_tested_count": len(selected_labels),
                "completed": len(ranked_labels),
                "completed_report_count": len(ranked_labels),
                "aborted_for_budget": len(aborted_labels),
                "portable_upgrade": 0,
                "tested_count": len(self._dedupe(ranked_labels + aborted_labels)),
                "tested_labels": self._dedupe(ranked_labels + aborted_labels),
                "artifact_valid": artifact_valid,
                "artifact_validation": validation,
                "fingerprint": experiment.fingerprint,
                "cache_hit": bool(cache_metadata.get("cache_hit")),
                "cache_status": str(cache_metadata.get("status") or "none"),
                "cache_key": cache_metadata.get("cache_key"),
                "validation_state": validation_state,
            }

        artifact = normalize_round_aware_artifact(payload)
        report_labels = [
            str(report.get("label"))
            for report in artifact.get("candidate_reports", [])
            if report.get("label")
        ]
        aborted_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("aborted_candidates", [])
            if label
        ]
        selected_labels = [
            str(label)
            for label in artifact.get("metadata", {}).get("selected_candidates", [])
            if label
        ]
        if not selected_labels:
            selected_labels = self._dedupe(report_labels + aborted_labels)
        verdict_counts = summarize_round_aware(artifact).get("verdict_counts", {})
        return {
            "experiment_id": experiment.experiment_id,
            "artifact_type": "round_aware",
            "gate": "bulk_gate",
            "source": self._source_for_experiment(experiment),
            "attempted": len(selected_labels),
            "selected_tested_count": len(selected_labels),
            "completed": len(report_labels),
            "completed_report_count": len(report_labels),
            "aborted_for_budget": len(aborted_labels),
            "portable_upgrade": int(verdict_counts.get("portable_upgrade", 0)),
            "tested_count": len(self._dedupe(report_labels + aborted_labels)),
            "tested_labels": self._dedupe(report_labels + aborted_labels),
            "artifact_valid": artifact_valid,
            "artifact_validation": validation,
            "fingerprint": experiment.fingerprint,
            "cache_hit": bool(cache_metadata.get("cache_hit")),
            "cache_status": str(cache_metadata.get("status") or "none"),
            "cache_key": cache_metadata.get("cache_key"),
            "validation_state": validation_state,
        }

    def _artifact_path_for_experiment(self, experiment: ExperimentRecord) -> Optional[Path]:
        for key in (
            "idea_library_summary",
            "round_aware_lane_approval",
            "idea_library",
            "round_aware",
        ):
            raw_path = experiment.artifact_paths.get(key)
            if raw_path:
                return Path(raw_path)
        return None

    def _artifact_validation(
        self,
        artifact_path: Optional[Path],
        previous_validation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if artifact_path is None:
            return {
                "exists": False,
                "path": None,
                "missing": True,
                "changed_since_last_validation": False,
                "changed_since_baseline": False,
                "baseline_present": bool(previous_validation),
                "validation_state": "missing",
            }
        resolved = Path(artifact_path)
        if not resolved.exists():
            return {
                "exists": False,
                "path": str(resolved),
                "missing": True,
                "changed_since_last_validation": False,
                "changed_since_baseline": False,
                "baseline_present": bool(previous_validation),
                "validation_state": "missing",
            }
        stat = resolved.stat()
        sha256 = sha256_file(resolved)
        mtime_ns = int(stat.st_mtime_ns)
        size_bytes = int(stat.st_size)
        previous_sha = None if not isinstance(previous_validation, dict) else previous_validation.get("sha256")
        previous_mtime = None if not isinstance(previous_validation, dict) else previous_validation.get("mtime_ns")
        previous_size = None if not isinstance(previous_validation, dict) else previous_validation.get("size_bytes")
        baseline_present = previous_sha is not None and previous_mtime is not None and previous_size is not None
        changed_since_last = baseline_present and (
            previous_sha != sha256 or int(previous_mtime) != mtime_ns or int(previous_size) != size_bytes
        )
        validation_state = "changed" if changed_since_last else ("valid" if baseline_present else "baseline_missing")
        return {
            "exists": True,
            "path": str(resolved),
            "sha256": sha256,
            "mtime_ns": mtime_ns,
            "size_bytes": size_bytes,
            "missing": False,
            "changed_since_last_validation": changed_since_last,
            "changed_since_baseline": changed_since_last,
            "baseline_present": baseline_present,
            "validation_state": validation_state,
        }

    def _artifact_validation_baseline(self, artifact_path: Optional[Path]) -> Dict[str, Any]:
        validation = self._artifact_validation(artifact_path)
        return {
            "path": validation.get("path"),
            "exists": validation.get("exists", False),
            "missing": validation.get("missing", True),
            "sha256": validation.get("sha256"),
            "mtime_ns": validation.get("mtime_ns"),
            "size_bytes": validation.get("size_bytes"),
        }

    def _official_record_key(
        self,
        candidate_label: str,
        run_ids: List[str],
        baseline_run_ids: List[str],
        logs_root: Path,
    ) -> str:
        return sha256_text(
            stable_json(
                {
                    "candidate_label": candidate_label,
                    "run_ids": sorted(run_ids),
                    "baseline_run_ids": sorted(baseline_run_ids),
                    "logs_root": str(logs_root),
                }
            )
        )

    def _official_record_artifacts_exist(self, record: Dict[str, Any]) -> bool:
        artifact_paths = record.get("artifact_paths", {})
        if not isinstance(artifact_paths, dict) or not artifact_paths:
            return False
        for raw_path in artifact_paths.values():
            if not raw_path or not Path(str(raw_path)).exists():
                return False
        return True

    def _source_for_experiment(self, experiment: ExperimentRecord) -> str:
        if isinstance(experiment.cache_metadata, dict) and experiment.cache_metadata.get("cache_hit"):
            return "exact_cache_reuse"
        summary = experiment.summary
        lowered = summary.lower()
        if "shared bootstrap" in lowered:
            return "shared_bootstrap"
        if "cached" in lowered:
            return "exact_cache_reuse"
        if "fresh" in lowered:
            return "fresh_evaluation"
        if " from " in summary:
            source = summary.split(" from ", 1)[1].split(" with ", 1)[0].strip().rstrip(".")
            if source:
                return self._freshness_from_source(source)
        if experiment.experiment_kind.endswith("_attach"):
            return "manual_attach"
        return "fresh_evaluation"
