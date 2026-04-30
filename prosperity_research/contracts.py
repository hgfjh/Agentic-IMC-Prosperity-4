"""Public tool schemas exposed by the prosperityResearch MCP server.

The schemas double as lightweight documentation for clients. They describe the
stable tool surface: session lifecycle, candidate generation, replay batches,
official evidence, cache observability, and direct algorithm experiments.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Dict, List


PUBLIC_TOOL_SCHEMAS: Dict[str, Dict[str, object]] = {
    "start_or_resume_session": {
        "description": "Create a new research session or reopen an existing one.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": ["string", "null"],
                    "description": "Existing session id to resume. Omit or null to start a new session.",
                },
                "objective": {
                    "type": "string",
                    "description": "Research goal, e.g. find low-correlation alpha in ASH_COATED_OSMIUM.",
                },
                "session_role": {
                    "type": ["string", "null"],
                    "enum": ["mixed", "generator", "evaluation", None],
                    "description": "Generator sessions focus on synthesis, evaluation sessions focus on durable screening/counting.",
                },
                "products": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Products in scope.",
                },
                "baseline_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "constraints": {
                    "type": "object",
                    "properties": {
                        "max_runtime_ms": {"type": ["integer", "null"]},
                        "trader_data_internal_safety_threshold": {
                            "type": ["integer", "null"],
                            "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                        },
                        "position_limits": {
                            "type": "object",
                            "additionalProperties": {"type": "integer"},
                        },
                        "must_be_uncorrelated_to": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                        },
                        "run_round_aware": {"type": ["boolean", "null"]},
                        "run_official_batch": {"type": ["boolean", "null"]},
                        "official_run_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                        },
                        "official_logs_root": {"type": ["string", "null"]},
                        "round_aware_candidate_labels": {
                            "oneOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ],
                            "description": "Candidate labels or a saved label artifact path / @path.",
                            "default": [],
                        },
                        "round_aware_candidate_label_path": {"type": ["string", "null"]},
                        "round_aware_seeds": {"type": ["integer", "null"]},
                        "force_fresh_eval": {"type": ["boolean", "null"]},
                        "auto_synthesize": {"type": ["boolean", "null"]},
                        "evaluate_latest_synthesized_only": {"type": ["boolean", "null"]},
                        "focus_family": {"type": ["string", "null"]},
                        "exclude_labels": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                        },
                        "include_historical_controls": {"type": ["boolean", "null"]},
                        "allow_quarantined": {"type": ["boolean", "null"]},
                        "artifact_cache_policy": {
                            "type": ["object", "null"],
                            "properties": {
                                "read_enabled": {"type": ["boolean", "null"]},
                                "write_enabled": {"type": ["boolean", "null"]},
                                "prune_on_write": {"type": ["boolean", "null"]},
                                "max_age_days": {"type": ["integer", "null"]},
                                "max_entries": {"type": ["integer", "null"]},
                                "max_size_bytes": {"type": ["integer", "null"]},
                                "artifact_cache_max_age_days": {"type": ["integer", "null"]},
                                "artifact_cache_max_entries": {"type": ["integer", "null"]},
                                "artifact_cache_max_size_bytes": {"type": ["integer", "null"]},
                            },
                            "additionalProperties": False,
                        },
                        "cache_policy": {
                            "type": ["object", "null"],
                            "properties": {
                                "read_enabled": {"type": ["boolean", "null"]},
                                "write_enabled": {"type": ["boolean", "null"]},
                                "prune_on_write": {"type": ["boolean", "null"]},
                                "max_age_days": {"type": ["integer", "null"]},
                                "max_entries": {"type": ["integer", "null"]},
                                "max_size_bytes": {"type": ["integer", "null"]},
                                "artifact_cache_max_age_days": {"type": ["integer", "null"]},
                                "artifact_cache_max_entries": {"type": ["integer", "null"]},
                                "artifact_cache_max_size_bytes": {"type": ["integer", "null"]},
                            },
                            "additionalProperties": False,
                        },
                        "artifact_cache_max_age_days": {"type": ["integer", "null"]},
                        "artifact_cache_max_entries": {"type": ["integer", "null"]},
                        "artifact_cache_max_size_bytes": {"type": ["integer", "null"]},
                        "synthesis_max_variants": {"type": ["integer", "null"]},
                        "recipe_budget_controls": {
                            "type": ["object", "null"],
                            "description": "Optional per-recipe synthesis caps/blocklists.",
                        },
                        "synthesis_mode": {
                            "type": ["string", "null"],
                            "enum": ["auto", "structural_only", "numeric_only", "motif_only", "ablation_only", None],
                        },
                    },
                    "additionalProperties": False,
                },
                "dataset_scope": {
                    "type": "object",
                    "properties": {
                        "round": {
                            "type": ["string", "integer", "null"],
                            "description": "Optional round selector, e.g. ROUND_1, ROUND_2, ROUND_3, ROUND_4, ROUND_5, 1, 2, 3, 4, or 5.",
                        },
                        "days": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional day/file selectors, e.g. day tokens or exact prices_*.csv names.",
                        },
                        "discovery_days": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Discovery/train day selectors used for normal candidate screening.",
                        },
                        "holdout_days": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Holdout day selectors required to pass before wait_official promotion.",
                        },
                    },
                    "additionalProperties": False,
                },
                "max_candidates_per_batch": {
                    "type": "integer",
                    "default": 5,
                },
            },
            "required": ["objective", "products"],
            "additionalProperties": False,
        },
    },
    "continue_session": {
        "description": "Advance research loop by one or more wrapper turns.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "guidance": {
                    "type": ["string", "null"],
                    "description": "Optional steering from user or Codex.",
                },
                "max_steps": {
                    "type": "integer",
                    "default": 1,
                },
                "approval_mode": {
                    "type": "string",
                    "enum": ["auto", "pause_before_patch_plan"],
                    "default": "pause_before_patch_plan",
                },
                "refresh_mode": {
                    "type": "string",
                    "enum": ["auto", "prefer_shared", "force_fresh"],
                    "default": "auto",
                },
                "run_round_aware": {"type": ["boolean", "null"]},
                "run_official_batch": {"type": ["boolean", "null"]},
                "round_aware_candidate_labels": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Candidate labels or a saved label artifact path / @path.",
                },
                "round_aware_candidate_label_path": {"type": ["string", "null"]},
                "official_run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "official_logs_root": {"type": ["string", "null"]},
                "official_result_records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate_id": {"type": ["string", "null"]},
                            "candidate_label": {"type": ["string", "null"]},
                            "run_ids": {"type": "array", "items": {"type": "string"}},
                            "baseline_run_ids": {"type": "array", "items": {"type": "string"}},
                            "logs_root": {"type": ["string", "null"]},
                            "notes": {"type": ["string", "null"]},
                            "official_bundle_hash": {"type": ["string", "null"]},
                            "expected_candidate_code_hash": {"type": ["string", "null"]},
                            "expected_candidate_canonical_source_hash": {"type": ["string", "null"]},
                            "expected_candidate_identity_hash": {"type": ["string", "null"]},
                            "allow_unverified_official_identity": {"type": ["boolean", "null"]},
                        },
                        "required": ["run_ids"],
                        "additionalProperties": False,
                    },
                },
                "candidate_batch_size": {"type": ["integer", "null"]},
                "evaluate_latest_synthesized_only": {"type": ["boolean", "null"]},
                "include_rejected_candidates": {"type": ["boolean", "null"]},
                "focus_family": {"type": ["string", "null"]},
                "exclude_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "include_historical_controls": {"type": ["boolean", "null"]},
                "allow_quarantined": {"type": ["boolean", "null"]},
                "detach": {"type": ["boolean", "null"]},
                "stale_operation_timeout_seconds": {"type": ["number", "null"]},
                "auto_synthesize": {"type": ["boolean", "null"]},
                "synthesis_max_variants": {"type": ["integer", "null"]},
                "recipe_budget_controls": {
                    "type": ["object", "null"],
                    "description": "Optional per-recipe synthesis caps/blocklists.",
                },
                "synthesis_mode": {
                    "type": ["string", "null"],
                    "enum": ["auto", "structural_only", "numeric_only", "motif_only", "ablation_only", None],
                },
                "run_round3_replay_batch": {"type": ["boolean", "null"]},
                "run_round4_replay_batch": {"type": ["boolean", "null"]},
                "run_round5_replay_batch": {"type": ["boolean", "null"]},
                "queue_shares": {"type": "array", "items": {"type": "number"}},
                "timestamp_max": {"type": ["integer", "null"]},
                "market_trade_lag": {"type": ["integer", "null"]},
                "deep_pair_proxy_fills": {"type": ["boolean", "null"]},
                "response_mode": {
                    "type": ["string", "null"],
                    "enum": ["full", "compact", "summary", "artifact_only", None],
                    "description": "Replay response size control; full artifacts are still written to disk.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "timeout_seconds": {"type": ["number", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "run_alpha_autoresearch_loop": {
        "description": "Run a fixed-budget alpha autoresearch loop with robust out-of-sample keep/discard scoring.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "max_iterations": {"type": "integer", "default": 3},
                "iteration_runtime_ms": {
                    "type": ["integer", "null"],
                    "description": "Fixed per-iteration evaluation budget persisted to the session for subprocess gates.",
                },
                "max_total_runtime_seconds": {"type": ["number", "null"]},
                "min_score_delta": {"type": ["number", "null"]},
                "candidate_batch_size": {"type": ["integer", "null"]},
                "synthesis_max_variants": {"type": ["integer", "null"]},
                "synthesis_mode": {
                    "type": ["string", "null"],
                    "enum": ["auto", "structural_only", "numeric_only", "motif_only", "ablation_only", None],
                },
                "recipe_budget_controls": {
                    "type": ["object", "null"],
                    "description": "Optional per-recipe synthesis caps/blocklists.",
                },
                "focus_family": {"type": ["string", "null"]},
                "exclude_labels": {"type": "array", "items": {"type": "string"}, "default": []},
                "auto_synthesize": {"type": ["boolean", "null"]},
                "evaluate_latest_synthesized_only": {"type": ["boolean", "null"]},
                "force_fresh": {"type": ["boolean", "null"]},
                "run_round_aware": {"type": ["boolean", "null"]},
                "run_round3_replay_batch": {"type": ["boolean", "null"]},
                "run_round4_replay_batch": {"type": ["boolean", "null"]},
                "run_round5_replay_batch": {"type": ["boolean", "null"]},
                "run_algorithm_experiments": {"type": ["boolean", "null"]},
                "continuous_agent_autoresearch": {
                    "type": ["boolean", "null"],
                    "description": "When true, outer agent must keep proposing agent_recipes and validating them until the allotted budget is exhausted.",
                },
                "agent_recipes": {
                    "type": "array",
                    "default": [],
                    "description": "Agent-authored algorithm.py variants forwarded to run_algorithm_autoresearch_experiments.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "hypothesis": {"type": ["string", "null"]},
                            "unified_diff": {"type": ["string", "null"]},
                            "source": {"type": ["string", "null"]},
                            "metadata": {"type": ["object", "null"]},
                        },
                        "required": ["label"],
                        "additionalProperties": False,
                    },
                },
                "research_program": {"type": ["string", "null"]},
                "algorithm_experiment_max_experiments": {"type": ["integer", "null"]},
                "algorithm_experiment_fixed_time_budget_seconds": {"type": ["number", "null"]},
                "algorithm_experiment_total_runtime_seconds": {"type": ["number", "null"]},
                "algorithm_experiment_timeout_seconds": {"type": ["number", "null"]},
                "algorithm_experiment_queue_share": {"type": ["number", "null"]},
                "algorithm_experiment_rounds": {
                    "type": "array",
                    "items": {"type": ["integer", "string"]},
                    "default": [],
                },
                "algorithm_experiment_variant_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "base_candidate_path": {"type": ["string", "null"]},
                "queue_shares": {"type": "array", "items": {"type": "number"}, "default": [0.10, 0.25, 0.50]},
                "timestamp_max": {"type": ["integer", "null"]},
                "market_trade_lag": {"type": ["integer", "null"]},
                "deep_pair_proxy_fills": {"type": ["boolean", "null"]},
                "response_mode": {
                    "type": ["string", "null"],
                    "enum": ["full", "compact", "summary", "artifact_only", None],
                    "description": "Replay response size control; full artifacts are still written to disk.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "timeout_seconds": {"type": ["number", "null"]},
                "approval_mode": {
                    "type": ["string", "null"],
                    "enum": ["auto", "pause_before_patch_plan", None],
                    "default": "auto",
                },
                "include_rejected_candidates": {"type": ["boolean", "null"]},
                "include_historical_controls": {"type": ["boolean", "null"]},
                "allow_quarantined": {"type": ["boolean", "null"]},
                "stop_on_promotion": {"type": ["boolean", "null"]},
                "stop_on_error": {"type": ["boolean", "null"]},
                "no_frontier_change_stop_count": {"type": ["integer", "null"]},
                "repeated_cache_stop_count": {"type": ["integer", "null"]},
                "empty_generated_labels_stop_count": {"type": ["integer", "null"]},
                "stale_operation_timeout_seconds": {"type": ["number", "null"]},
                "detach": {"type": ["boolean", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "get_session_status": {
        "description": "Fetch current durable session state.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "include_details": {"type": ["boolean", "null"]},
                "compact": {"type": ["boolean", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "get_compact_session_status": {
        "description": "Fetch compact session state for lightweight polling.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "include_replay_rows": {"type": ["boolean", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "cancel_session_operation": {
        "description": "Request cooperative cancellation for current detached session operation.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "operation_id": {"type": ["string", "null"]},
                "reason": {"type": ["string", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "refresh_official_promotion_calibration": {
        "description": "Admin tool: reload current official promotion calibration or rebuild it from source artifacts and reload it.",
        "input_schema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["reload", "rebuild"],
                    "default": "rebuild",
                },
            },
            "additionalProperties": False,
        },
    },
    "get_top_candidates": {
        "description": "Return current ranked candidate frontier.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "limit": {
                    "type": "integer",
                    "default": 5,
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "request_patch_plan": {
        "description": "Convert promising candidate into a Codex-facing implementation plan.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "candidate_id": {"type": ["string", "null"]},
                "candidate_label": {"type": ["string", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "export_session_report": {
        "description": "Dump a session summary for archival or note-taking.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "format": {
                    "type": "string",
                    "enum": ["markdown", "json"],
                    "default": "markdown",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "record_official_batch": {
        "description": "Attach official rerun results to a specific candidate asynchronously.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "candidate_id": {"type": ["string", "null"]},
                "candidate_label": {"type": ["string", "null"]},
                "run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "baseline_run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "logs_root": {"type": ["string", "null"]},
                "notes": {"type": ["string", "null"]},
                "official_bundle_hash": {"type": ["string", "null"]},
                "expected_candidate_code_hash": {"type": ["string", "null"]},
                "expected_candidate_canonical_source_hash": {"type": ["string", "null"]},
                "expected_candidate_identity_hash": {"type": ["string", "null"]},
                "allow_unverified_official_identity": {"type": ["boolean", "null"]},
            },
            "required": ["session_id", "run_ids"],
            "additionalProperties": False,
        },
    },
    "generate_official_rerun_bundle": {
        "description": "Build a saved rerun request bundle for top wait_official candidates.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "limit": {"type": ["integer", "null"]},
                "baseline_run_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                },
                "candidate_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "Optional explicit wait_official labels to include before applying limit/ranking.",
                },
                "logs_root": {"type": ["string", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "report_promotion_hit_rates": {
        "description": "Show promotion hit-rate dashboard by product family and motif / recipe.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "limit": {"type": ["integer", "null"]},
                "mode": {
                    "type": ["string", "null"],
                    "enum": ["event", "unique_label", None],
                    "description": "event counts all evidence events; unique_label counts each label once per outcome.",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "ingest_official_results": {
        "description": "Bulk-ingest candidate-bound official rerun results and immediately refresh promotion state.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "records": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "candidate_id": {"type": ["string", "null"]},
                            "candidate_label": {"type": ["string", "null"]},
                            "run_ids": {"type": "array", "items": {"type": "string"}},
                            "baseline_run_ids": {"type": "array", "items": {"type": "string"}, "default": []},
                            "logs_root": {"type": ["string", "null"]},
                            "notes": {"type": ["string", "null"]},
                            "official_bundle_hash": {"type": ["string", "null"]},
                            "expected_candidate_code_hash": {"type": ["string", "null"]},
                            "expected_candidate_canonical_source_hash": {"type": ["string", "null"]},
                            "expected_candidate_identity_hash": {"type": ["string", "null"]},
                            "allow_unverified_official_identity": {"type": ["boolean", "null"]},
                        },
                        "required": ["run_ids"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["session_id", "records"],
            "additionalProperties": False,
        },
    },
    "generate_candidate_batch": {
        "description": "Generate a deterministic next experiment batch from registry, history, and session evidence.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "batch_size": {
                    "type": "integer",
                    "default": 5,
                },
                "include_rejected": {"type": ["boolean", "null"]},
                "focus_family": {"type": ["string", "null"]},
                "exclude_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "include_historical_controls": {"type": ["boolean", "null"]},
                "allow_quarantined": {"type": ["boolean", "null"]},
                "persist": {"type": ["boolean", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "attach_session_artifact": {
        "description": "Attach an externally-generated bulk artifact to a session and refresh durable evidence/state.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "artifact_type": {
                    "type": "string",
                    "enum": ["idea_library", "round_aware"],
                },
                "artifact_path": {"type": "string"},
                "source": {
                    "type": ["string", "null"],
                    "description": "Optional source label such as direct_bulk_run, shared, or manual_attach.",
                },
            },
            "required": ["session_id", "artifact_type", "artifact_path"],
            "additionalProperties": False,
        },
    },
    "synthesize_candidate_variants": {
        "description": "Create deterministic candidate variants from parent candidates; ROUND_3 sessions use first-class Round 3 templates instead of legacy Pepper/Osmium recipes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "parent_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "max_variants": {
                    "type": "integer",
                    "default": 3,
                },
                "mode": {
                    "type": ["string", "null"],
                    "enum": ["auto", "structural_only", "numeric_only", "motif_only", "ablation_only", None],
                },
                "recipe_budget_controls": {
                    "type": ["object", "null"],
                    "description": "Optional per-recipe synthesis caps/blocklists.",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "generate_around_candidate": {
        "description": "Generate new candidate variants around a specific anchor candidate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "candidate_id": {"type": ["string", "null"]},
                "candidate_label": {"type": ["string", "null"]},
                "max_variants": {"type": ["integer", "null"]},
                "parent_window": {
                    "type": ["integer", "null"],
                    "description": "Maximum parent labels to pass into synthesis after local-search ranking.",
                },
                "radius": {
                    "type": ["integer", "null"],
                    "description": "Maximum local-search tier/depth to consider around the anchor candidate.",
                },
                "descendant_bias": {
                    "type": ["number", "null"],
                    "description": "Optional score boost for descendants of the anchor; larger values favor deeper anchor-family branches.",
                },
                "exclude_negative_neighbors": {
                    "type": ["boolean", "null"],
                    "description": "When true, exclude locally-related candidates with clearly negative accumulated history from parent seeding.",
                },
                "radius_shape": {
                    "type": ["string", "null"],
                    "enum": ["flat", "linear", "steep", None],
                    "description": "How aggressively farther local-search tiers are downweighted.",
                },
                "use_adaptive_controls": {
                    "type": ["boolean", "null"],
                    "description": "When true or omitted, learn default local-search knobs from winning/losing nearby lineages unless explicitly overridden.",
                },
                "mode": {
                    "type": ["string", "null"],
                    "enum": ["auto", "structural_only", "numeric_only", "motif_only", "ablation_only", None],
                },
                "recipe_budget_controls": {
                    "type": ["object", "null"],
                    "description": "Optional per-recipe synthesis caps/blocklists.",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "ablate_candidate": {
        "description": "Generate ablation variants for a specific candidate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "candidate_id": {"type": ["string", "null"]},
                "candidate_label": {"type": ["string", "null"]},
                "max_variants": {"type": ["integer", "null"]},
                "recipe_budget_controls": {
                    "type": ["object", "null"],
                    "description": "Optional per-recipe synthesis caps/blocklists.",
                },
                "timeout_seconds": {
                    "type": ["number", "null"],
                    "description": "Optional wall-clock guard for ablation synthesis/post-processing.",
                },
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "quarantine_family": {
        "description": "Manually quarantine a product family/kind from future fresh batches.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "product_family": {"type": "string"},
                "kind": {"type": ["string", "null"]},
                "reason": {"type": ["string", "null"]},
            },
            "required": ["session_id", "product_family"],
            "additionalProperties": False,
        },
    },
    "report_unexplained_outcomes": {
        "description": "Show top unexplained winners and losers from accumulated history.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "limit": {"type": ["integer", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "report_cache_reuse": {
        "description": "Show cross-session reuse of exact cached evaluation artifacts and optionally prune stale cache entries first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": ["string", "null"],
                    "description": "Optional session id whose cache policy constraints should shape report/prune behavior.",
                },
                "limit": {"type": ["integer", "null"]},
                "prune": {"type": ["boolean", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "report_cache_observability": {
        "description": "Show read-only artifact-cache health, stale/orphaned entries, and reclaimable bytes without pruning.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": ["string", "null"],
                    "description": "Optional session id whose cache policy constraints should shape observability.",
                },
                "limit": {"type": ["integer", "null"]},
                "budget_seconds": {
                    "type": ["number", "null"],
                    "description": "Optional caller wall-clock budget; <=3600 returns a lightweight guard unless force_expensive_scan is true.",
                },
                "force_expensive_scan": {
                    "type": ["boolean", "null"],
                    "description": "Force full artifact-cache observability scan even inside tight budgets.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "preflight_eval_cache": {
        "description": "Explain exact eval-cache would-hit/would-miss status for selected candidates before running expensive evaluation subprocesses.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "candidate_labels": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Candidate labels or a saved label artifact path / @path.",
                    "default": [],
                },
                "include_latest_generated": {"type": ["boolean", "null"]},
                "evaluate_latest_synthesized_only": {"type": ["boolean", "null"]},
                "run_round_aware": {"type": ["boolean", "null"]},
                "run_idea_library": {"type": ["boolean", "null"]},
            },
            "required": ["session_id"],
            "additionalProperties": False,
        },
    },
    "get_round3_context": {
        "description": "Build a Round 3 research context from ROUND_3 data, official Round 3 logs, and replay artifacts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "latest": {"type": ["integer", "null"], "default": 5},
                "round_root": {"type": ["string", "null"]},
                "logs_root": {"type": ["string", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "score_round3_official_logs": {
        "description": "Score Round 3 official logs with product-agnostic PnL, drawdown, Sharpe/Sortino proxy, fills, and cliff attribution.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "run_ids": {"type": "array", "items": {"type": "string"}, "default": []},
                "latest": {"type": ["integer", "null"]},
                "logs_root": {"type": ["string", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "run_round3_replay_batch": {
        "description": "Run the Round 3 replay stack for a candidate: taker, passive q-sweep, and day-2 drawdown gate.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "candidate_path": {"type": ["string", "null"]},
                "candidate_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "Candidate labels to replay as a sweep; avoids algorithm.py fallback.",
                },
                "days": {"type": "array", "items": {"type": "integer"}, "default": [0, 1, 2]},
                "queue_shares": {"type": "array", "items": {"type": "number"}, "default": [0.10, 0.25, 0.50]},
                "include_taker": {"type": ["boolean", "null"]},
                "include_day2_q25": {"type": ["boolean", "null"]},
                "timestamp_max": {"type": ["integer", "null"]},
                "response_mode": {
                    "type": ["string", "null"],
                    "enum": ["full", "compact", "summary", "artifact_only", None],
                    "description": "Return full report, compact summary, or artifact pointer only.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "timeout_seconds": {"type": ["number", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "run_round4_replay_batch": {
        "description": "Run the Round 4 counterparty-aware replay stack for a candidate with lagged market trades.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "candidate_path": {"type": ["string", "null"]},
                "candidate_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "Candidate labels to replay as a sweep; avoids algorithm.py fallback.",
                },
                "days": {"type": "array", "items": {"type": "integer"}, "default": [1, 2, 3]},
                "queue_shares": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.25, 0.50]},
                "include_taker": {"type": ["boolean", "null"]},
                "include_day3_q25": {"type": ["boolean", "null"]},
                "timestamp_max": {"type": ["integer", "null"]},
                "market_trade_lag": {"type": ["integer", "null"]},
                "deep_pair_proxy_fills": {"type": ["boolean", "null"]},
                "response_mode": {
                    "type": ["string", "null"],
                    "enum": ["full", "compact", "summary", "artifact_only", None],
                    "description": "Return full report, compact summary, or artifact pointer only.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "timeout_seconds": {"type": ["number", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "run_round5_replay_batch": {
        "description": "Run the Round 5 all-product replay stack for a candidate with day 2/3 discovery and day 4 holdout support.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "candidate_path": {"type": ["string", "null"]},
                "candidate_labels": {
                    "type": "array",
                    "items": {"type": "string"},
                    "default": [],
                    "description": "Candidate labels to replay as a sweep; avoids algorithm.py fallback.",
                },
                "days": {"type": "array", "items": {"type": "integer"}, "default": [2, 3, 4]},
                "queue_shares": {"type": "array", "items": {"type": "number"}, "default": [0.0, 0.25]},
                "include_taker": {"type": ["boolean", "null"]},
                "include_day4_q25": {"type": ["boolean", "null"]},
                "timestamp_max": {"type": ["integer", "null"]},
                "market_trade_lag": {"type": ["integer", "null"]},
                "response_mode": {
                    "type": ["string", "null"],
                    "enum": ["full", "compact", "summary", "artifact_only", None],
                    "description": "Return full report, compact summary, or artifact pointer only.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "timeout_seconds": {"type": ["number", "null"]},
                "detach": {"type": ["boolean", "null"]},
                "stale_operation_timeout_seconds": {"type": ["number", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    "run_algorithm_autoresearch_experiments": {
        "description": "Run Karpathy-style agent-authored or deterministic algorithm.py experiments with a fixed validation budget, replay metrics, and keep/discard ratchet.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": ["string", "null"]},
                "base_candidate_path": {"type": ["string", "null"]},
                "rounds": {"type": "array", "items": {"type": ["integer", "string"]}, "default": [3, 4]},
                "variant_labels": {"type": "array", "items": {"type": "string"}, "default": []},
                "agent_recipes": {
                    "type": "array",
                    "default": [],
                    "description": "Agent-authored algorithm.py variants. Each item supplies label plus either unified_diff or full source.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "label": {"type": "string"},
                            "hypothesis": {"type": ["string", "null"]},
                            "unified_diff": {"type": ["string", "null"]},
                            "source": {"type": ["string", "null"]},
                            "metadata": {"type": ["object", "null"]},
                        },
                        "required": ["label"],
                        "additionalProperties": False,
                    },
                },
                "research_program": {
                    "type": ["string", "null"],
                    "description": "Human-readable research instruction/program text logged with the experiment, analogous to Karpathy autoresearch program.md.",
                },
                "max_experiments": {"type": "integer", "default": 6},
                "fixed_time_budget_seconds": {
                    "type": ["number", "null"],
                    "description": "Fixed wall-clock validation budget for this experiment call. When set, defaults total and per-replay timeout to this value unless explicit timeout fields override it.",
                },
                "max_total_runtime_seconds": {"type": "number", "default": 180.0},
                "per_experiment_timeout_seconds": {"type": "number", "default": 60.0},
                "timestamp_max": {"type": ["integer", "null"]},
                "queue_share": {"type": "number", "default": 0.25},
                "market_trade_lag": {"type": ["integer", "null"]},
                "deep_pair_proxy_fills": {"type": ["boolean", "null"]},
                "materialize_only": {
                    "type": ["boolean", "null"],
                    "description": "Create deterministic algorithm.py variants and persist the experiment artifact without running replay validation.",
                },
                "trader_data_internal_safety_threshold": {
                    "type": ["integer", "null"],
                    "description": "Internal promotion safety threshold for max traderData length; official architecture truncation remains 50000 chars.",
                },
                "include_baseline": {"type": ["boolean", "null"]},
                "detach": {"type": ["boolean", "null"]},
                "stale_operation_timeout_seconds": {"type": ["number", "null"]},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
}


def list_public_tools() -> List[Dict[str, object]]:
    tools: List[Dict[str, object]] = []
    for name, definition in PUBLIC_TOOL_SCHEMAS.items():
        tools.append(
            {
                "name": name,
                "description": definition["description"],
                "inputSchema": deepcopy(definition["input_schema"]),
            }
        )
    return tools
