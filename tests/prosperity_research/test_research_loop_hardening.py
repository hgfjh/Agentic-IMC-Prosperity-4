from __future__ import annotations

import difflib
import json
import time
from uuid import uuid4
from pathlib import Path

import pytest

from prosperity_research.candidate_registry import (
    CandidateSpec,
    candidate_label_header,
    candidate_metadata_for_path,
    candidate_metadata_header,
    generated_candidate_path_for_label,
    load_candidate_registry,
)
from prosperity_research.candidate_preflight import preflight_path as preflight_candidate_path
from prosperity_research.contracts import PUBLIC_TOOL_SCHEMAS
from prosperity_research.official_calibration import _validate_official_promotion_calibration, promotion_policy_for_round
from prosperity_research.promotion import evaluate_promotion
from prosperity_research.research_history import ResearchHistoryStore
from prosperity_research.service import OperationCancelled, ProsperityResearchService
from prosperity_research.session_store import CandidateRecord, ResearchSessionStore, sha256_file
from scripts import prosperity_research_cli as research_cli
from scripts.prosperity_research_mcp_server import StdioJsonRpcServer


def make_work_dir(name: str) -> Path:
    path = Path("tests") / "_tmp" / f"{name}_{uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def service_for_tmp(tmp_path: Path) -> ProsperityResearchService:
    service = ProsperityResearchService.__new__(ProsperityResearchService)
    service.store = ResearchSessionStore(tmp_path / "sessions")
    service.history_store = ResearchHistoryStore(tmp_path / "history.json")
    service.shared_idea_library_path = tmp_path / "idea.json"
    service.shared_round_aware_path = tmp_path / "round.json"
    service.candidate_registry = {}
    service.official_promotion_calibration = {
        "promotion_floors": {
            "median_profit_min": 0.0,
            "q1_like_profit_min": 0.0,
            "min_profit_min": 0.0,
            "median_max_drawdown_delta_max": 0.0,
            "median_profit_delta_min": 0.0,
            "q1_like_profit_delta_min": 0.0,
        }
    }
    return service


def test_manifest_save_retries_transient_replace_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    store = ResearchSessionStore(make_work_dir("manifest_retry") / "sessions")
    session = store.create(objective="retry", products=["VEV_4000"])
    original_replace = Path.replace
    calls = {"count": 0}

    def flaky_replace(self: Path, target: Path) -> Path:
        if self.name.startswith("manifest.json.") and calls["count"] == 0:
            calls["count"] += 1
            raise PermissionError("transient Windows replace lock")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    session.last_summary = "retry save survived"
    store.save(session)

    assert calls["count"] == 1
    assert store.load(session.session_id).last_summary == "retry save survived"
    assert not list(store.session_dir(session.session_id).glob("manifest.json.*.tmp"))


def test_history_save_retries_transient_replace_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    store = ResearchHistoryStore(make_work_dir("history_retry") / "history.json")
    original_replace = Path.replace
    calls = {"count": 0}

    def flaky_replace(self: Path, target: Path) -> Path:
        if self.name == "history.tmp" and calls["count"] == 0:
            calls["count"] += 1
            raise PermissionError("transient Windows history replace lock")
        return original_replace(self, target)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    store.save({"schema_version": 3, "candidates": {}})

    assert calls["count"] == 1
    assert store.load()["schema_version"] == 3


def test_compact_status_uses_cached_metrics_without_replay_artifact_glob(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = service_for_tmp(make_work_dir("compact_no_replay_glob"))
    session = service.store.create(objective="compact", products=["VEV_4000"])
    service._update_session_metrics(session)
    service.store.save(session)

    def fail_replay_artifact_scan(_session):
        raise AssertionError("compact status should not glob replay sweep artifacts")

    monkeypatch.setattr(service, "_replay_artifact_cache_key", fail_replay_artifact_scan)

    compact = service.get_compact_session_status({"session_id": session.session_id})

    assert compact["session_id"] == session.session_id
    assert compact["replay"]["full_sweep_json_scan"] is False


def test_compact_status_omits_replay_rows_by_default() -> None:
    service = service_for_tmp(make_work_dir("compact_no_replay_rows"))
    session = service.store.create(objective="compact rows", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    session.evidence_snapshots["round5_replay_candidates"] = {
        "artifact_path": str(make_work_dir("compact_rows_artifact") / "round5_sweep.json"),
        "batch_kind": "round5_replay_candidate_sweep",
        "status": "completed",
        "candidate_labels": ["r5_a"],
        "candidate_count": 1,
        "completed_candidate_labels": ["r5_a"],
        "completed_candidate_count": 1,
        "candidate_metric_summaries": [{"candidate_label": "r5_a", "pass": True, "hard_safety_pass": True}],
        "pass_count": 1,
        "response_mode": "compact",
        "generated_at": "2026-04-28T00:00:00+00:00",
        "updated_at": "2026-04-28T00:00:01+00:00",
    }
    service._update_session_metrics(session)
    service.store.save(session)

    compact = service.get_compact_session_status({"session_id": session.session_id})
    verbose = service.get_compact_session_status({"session_id": session.session_id, "include_replay_rows": True})

    assert "rows" not in compact["replay"]
    assert compact["replay"]["row_count"] == 1
    assert len(verbose["replay"]["rows"]) == 1


def test_official_artifact_identity_rejects_missing_identity() -> None:
    tmp_path = make_work_dir("official_missing")
    service = service_for_tmp(tmp_path)
    artifact = tmp_path / "official.json"
    artifact.write_text(json.dumps({"runs": [{"id": "1", "median_profit": 1.0}]}))

    with pytest.raises(ValueError, match="no candidate_identity hashes"):
        service._validate_official_artifact_identity(
            "candidate",
            artifact,
            {"expected_candidate_code_hash": "abc123"},
        )


def test_official_artifact_identity_rejects_partial_identity() -> None:
    tmp_path = make_work_dir("official_partial")
    service = service_for_tmp(tmp_path)
    artifact = tmp_path / "official.json"
    artifact.write_text(
        json.dumps(
            {
                "runs": [
                    {"id": "ok", "candidate_identity": {"candidate_code_hash": "abc123"}},
                    {"id": "missing"},
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="partial candidate_identity coverage"):
        service._validate_official_artifact_identity(
            "candidate",
            artifact,
            {"expected_candidate_code_hash": "ABC123"},
        )


def test_official_artifact_identity_accepts_canonical_source_match() -> None:
    tmp_path = make_work_dir("official_canonical_identity")
    service = service_for_tmp(tmp_path)
    candidate = tmp_path / "candidate.py"
    sidecar = tmp_path / "official.py"
    candidate.write_text("VALUE = 1\n\ndef run():\n    return VALUE\n", newline="\n")
    sidecar.write_text("VALUE = 1\r\n\r\ndef run():\r\n    return VALUE", newline="")
    artifact = tmp_path / "official.json"
    artifact.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "id": "official",
                        "candidate_identity": {
                            "candidate_code_hash": sha256_file(sidecar),
                            "candidate_path": str(sidecar),
                            "identity_source": "sidecar_py",
                        },
                    }
                ]
            }
        )
    )

    result = service._validate_official_artifact_identity(
        "candidate",
        artifact,
        {
            "expected_candidate_code_hash": sha256_file(candidate),
            "current_candidate_path": str(candidate),
        },
    )

    assert result["checked"] is True
    assert result["canonical_source_match_count"] == 1
    reconciliation = result["canonical_source_matches"][0]["hash_reconciliation"]
    assert reconciliation["matched"] is True
    assert reconciliation["match_kind"] == "canonical_python_source"


def test_official_artifact_identity_rejects_real_source_mismatch() -> None:
    tmp_path = make_work_dir("official_canonical_mismatch")
    service = service_for_tmp(tmp_path)
    candidate = tmp_path / "candidate.py"
    sidecar = tmp_path / "official.py"
    candidate.write_text("VALUE = 1\n\ndef run():\n    return VALUE\n")
    sidecar.write_text("VALUE = 2\n\ndef run():\n    return VALUE\n")
    artifact = tmp_path / "official.json"
    artifact.write_text(
        json.dumps(
            {
                "runs": [
                    {
                        "id": "official",
                        "candidate_identity": {
                            "candidate_code_hash": sha256_file(sidecar),
                            "candidate_path": str(sidecar),
                            "identity_source": "sidecar_py",
                        },
                    }
                ]
            }
        )
    )

    with pytest.raises(ValueError, match="candidate hash mismatch"):
        service._validate_official_artifact_identity(
            "candidate",
            artifact,
            {
                "expected_candidate_code_hash": sha256_file(candidate),
                "current_candidate_path": str(candidate),
            },
        )


def test_cache_reuse_report_marks_expired_entries_stale() -> None:
    tmp_path = make_work_dir("cache_expired")
    service = service_for_tmp(tmp_path)
    paths = service._artifact_cache_paths("idea_library", "expired")
    paths["artifact"].parent.mkdir(parents=True, exist_ok=True)
    paths["artifact"].write_text(json.dumps({"ok": True}))
    baseline = service._artifact_validation(paths["artifact"])
    paths["metadata"].write_text(
        json.dumps(
            {
                "artifact_type": "idea_library",
                "cache_key": "expired",
                "created_at": "2000-01-01T00:00:00+00:00",
                "last_used_at": "2000-01-01T00:00:00+00:00",
                "validation_baseline": baseline,
            }
        )
    )

    report = service._build_cache_reuse_report(limit=10)
    row = next(item for item in report["top_cache_entries"] if item["cache_key"] == "expired")

    assert row["stale"] is True
    assert row["stale_reason"] == "expired"
    assert report["stale_entry_count"] >= 1


def test_eval_cache_preflight_rejects_partial_budget_artifact() -> None:
    tmp_path = make_work_dir("cache_partial")
    service = service_for_tmp(tmp_path)
    session = service.store.create(
        objective="cache partial",
        products=["ASH_COATED_OSMIUM"],
        constraints={"max_runtime_ms": 600000},
    )
    descriptor = service._idea_library_cache_descriptor(session, ["candidate"])
    paths = service._artifact_cache_paths("idea_library", descriptor["cache_key"])
    paths["artifact"].parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "metadata": {"total_budget_seconds": 600.0},
        "ranked_candidates": [{"label": "candidate", "aborted_for_budget": True}],
    }
    paths["artifact"].write_text(json.dumps(artifact, sort_keys=True))
    paths["metadata"].write_text(
        json.dumps(
            {
                "artifact_type": "idea_library",
                "cache_key": descriptor["cache_key"],
                "validation_baseline": service._artifact_validation_baseline(paths["artifact"]),
                "created_at": "2026-01-01T00:00:00+00:00",
                "total_budget_seconds": 600.0,
            }
        )
    )

    check = service._cache_preflight_check(session, "idea_library", descriptor)

    assert check["would_miss"] is True
    assert check["miss_reason"] == "cache_partial_or_timed_out"


def test_promotion_dashboard_count_grain_modes() -> None:
    tmp_path = make_work_dir("dashboard")
    service = service_for_tmp(tmp_path)
    session = service.store.create(objective="dash", products=["ASH_COATED_OSMIUM"])
    history = {
        "candidates": {
            "a": {
                "label": "a",
                "product_family": "osmium",
                "recipe": "r",
                "seen_count": 3,
                "local_pass_count": 2,
            }
        }
    }
    service.history_store.load = lambda: history  # type: ignore[method-assign]

    cumulative = service._promotion_hit_rate_dashboard(session, mode="event", include_campaigns=False)
    unique = service._promotion_hit_rate_dashboard(session, mode="unique_label", include_campaigns=False)

    assert cumulative["event_mode_alias_for"] == "cumulative_label"
    assert cumulative["event_based_counts"] is False
    assert cumulative["product_family"][0]["local_pass_count"] == 2
    assert unique["product_family"][0]["local_pass_count"] == 1
    assert unique["count_grain"] == "unique_candidate_label"


def test_realized_synthesis_coverage_reports_forecast_overstatement() -> None:
    tmp_path = make_work_dir("coverage")
    service = service_for_tmp(tmp_path)
    coverage = service._realized_synthesis_cluster_coverage(
        [
            {"label": "a", "clone_cluster_id": "cluster_one", "semantic_fingerprint": "fp1"},
            {"label": "b", "clone_cluster_id": "cluster_one", "semantic_fingerprint": "fp1"},
        ],
        {"expected_distinct_cluster_count": 3},
    )

    assert coverage["realized_distinct_cluster_count"] == 1
    assert coverage["forecast_error"] == -2
    assert coverage["forecast_overstated"] is True


def test_status_without_details_reuses_metrics_cache() -> None:
    tmp_path = make_work_dir("status")
    service = service_for_tmp(tmp_path)
    session = service.store.create(objective="status", products=["ASH_COATED_OSMIUM"])
    cache_key = service._session_metrics_cache_key(session)
    session.evidence_snapshots["session_metrics"] = {
        "_metrics_cache_key": cache_key,
        "tested_unique_count": 0,
        "generated_unique_count": 0,
        "evaluation_totals": {},
        "cumulative_evaluation_totals": {},
    }
    service.store.save(session)

    def fail_update(_session):
        raise AssertionError("metrics recomputed despite cache hit")

    service._update_session_metrics = fail_update  # type: ignore[method-assign]
    status = service.get_session_status({"session_id": session.session_id})

    assert status["evaluated_count"] == 0


def test_pre_synthesis_forecast_uses_supplied_history_snapshot() -> None:
    tmp_path = make_work_dir("forecast")
    service = service_for_tmp(tmp_path)
    candidate_path = tmp_path / "candidate.py"
    candidate_path.write_text(
        "# Candidate Label: parent\n"
        "# Candidate Metadata: {\"recipe\":\"family_isolate\",\"family\":\"osmium\",\"clone_cluster_id\":\"cluster_parent\"}\n"
        "class Trader:\n"
        "    pass\n"
    )
    service.candidate_registry = {
        "parent": CandidateSpec(
            label="parent",
            path=str(candidate_path),
            thesis="parent",
            kind="candidate",
            product_family="osmium",
            source="test",
        )
    }
    session = service.store.create(objective="osmium", products=["ASH_COATED_OSMIUM"])
    history = {"candidates": {}, "families": {}, "clone_clusters": {}}
    service.history_store.load = lambda: (_ for _ in ()).throw(AssertionError("history reloaded"))  # type: ignore[method-assign]

    forecast = service._pre_synthesis_coverage_forecast(
        session,
        ["parent"],
        mode="auto",
        max_variants=2,
        history_data=history,
    )

    assert forecast["planner_kind"] == "pre_synthesis_semantic_cluster_coverage"
    assert forecast["forecast_is_authoritative"] is False


def test_metadata_cache_invalidates_by_mtime_and_size() -> None:
    tmp_path = make_work_dir("metadata_cache")
    path = tmp_path / "candidate.py"
    path.write_text("# Candidate Metadata: {\"recipe\":\"first\"}\n")
    assert candidate_metadata_for_path(path)["recipe"] == "first"

    path.write_text("# Candidate Metadata: {\"recipe\":\"second\"}\n# extra\n")
    assert candidate_metadata_for_path(path)["recipe"] == "second"


def test_promotion_requires_holdout_before_wait_official() -> None:
    candidate = {
        "label": "candidate",
        "kind": "candidate",
        "suite_verdict": "eligible_for_official_batch",
        "restore_verdict": "self_check_pass",
        "estimated_edge": 10.0,
        "metadata": {
            "locality_pass": True,
            "restore_pass": True,
            "holdout_required": True,
            "round_aware": {"verdict": "portable_upgrade"},
            "fresh_metrics": {"min_median_total_pnl_delta": 1.0, "min_q1_total_pnl_delta": 1.0},
        },
    }

    blocked = evaluate_promotion(candidate, None, {"promotion_floors": {}})
    candidate["metadata"]["holdout_round_aware"] = {"holdout_pass": True}
    passed = evaluate_promotion(candidate, None, {"promotion_floors": {}})

    assert blocked["decision"] != "wait_official"
    assert "holdout_missing_or_failed" in blocked["reasons"]
    assert passed["decision"] == "wait_official"


def test_algorithm_official_positive_overrides_null_restore_locality_gates() -> None:
    candidate = {
        "label": "algo_exp_c5c1db382d_v5100_entry_after50_registered_cap1_b7",
        "kind": "algorithm_autoresearch_experiment",
        "suite_verdict": "eligible_for_official_batch",
        "restore_verdict": "not_run",
        "estimated_edge": 374.5,
        "metadata": {
            "kind": "algorithm_autoresearch_experiment",
            "source": "algorithm_autoresearch",
            "recipe": "agent_algorithm_autoresearch",
            "holdout_required": True,
            "holdout_round_aware": {"holdout_pass": True},
            "round_aware": {"verdict": "self_check_pass", "source": "algorithm_autoresearch_replay"},
            "fresh_metrics": {
                "min_median_total_pnl_delta": 10.711,
                "min_q1_total_pnl_delta": 10.711,
                "worst_median_max_drawdown_delta": 59.5,
            },
        },
    }
    official = {
        "median_profit": 261.22792053222656,
        "q1_like_profit": 261.22792053222656,
        "min_profit": 261.22792053222656,
        "median_profit_delta_vs_baseline": 8.0,
        "q1_like_profit_delta_vs_baseline": 8.0,
        "median_max_drawdown_delta_vs_baseline": 0.0,
        "identity_guard": {"checked": True},
        "official_artifact_identity": {
            "checked": True,
            "allow_unverified": False,
            "missing_identity_run_count": 0,
            "observed_count": 1,
        },
    }

    decision = evaluate_promotion(candidate, official, service_for_tmp(make_work_dir("promotion_override")).official_promotion_calibration)

    assert decision["decision"] == "promote"
    assert decision["checks"]["official_algorithm_experiment_override"] is True
    assert decision["checks"]["restore_pass_original"] is False
    assert decision["checks"]["locality_pass_original"] is False
    assert decision["checks"]["catastrophic_lane_fail_original"] is True
    assert "restore_gate_fail" not in decision["reasons"]
    assert "locality_gate_fail" not in decision["reasons"]
    assert "catastrophic_lane_fail" not in decision["reasons"]


def test_official_calibration_validates_round_scoped_floors() -> None:
    calibration = _validate_official_promotion_calibration(
        {
            "promotion_floors": {
                "median_profit_min": 100.0,
                "q1_like_profit_min": 90.0,
                "min_profit_min": 80.0,
                "median_max_drawdown_delta_max": 0.0,
                "median_profit_delta_min": 0.0,
                "q1_like_profit_delta_min": 0.0,
            },
            "round_promotion_floors": {
                "ROUND_4": {
                    "promotion_floors": {
                        "median_profit_min": 0.0,
                        "q1_like_profit_min": 0.0,
                        "min_profit_min": 0.0,
                        "median_max_drawdown_delta_max": 0.0,
                        "median_profit_delta_min": 1.0,
                        "q1_like_profit_delta_min": 1.0,
                    },
                    "require_baseline_delta": True,
                    "require_official_fill_posterior": True,
                }
            },
        },
        source_path=Path("calibration.json"),
    )

    policy = promotion_policy_for_round(calibration, "ROUND_4")

    assert policy["promotion_floors"]["median_profit_delta_min"] == 1.0
    assert policy["require_baseline_delta"] is True
    assert policy["require_official_fill_posterior"] is True


def test_round4_promotion_requires_baseline_delta_and_fill_posterior() -> None:
    candidate = {
        "label": "round4_candidate",
        "kind": "algorithm_autoresearch_experiment",
        "suite_verdict": "eligible_for_official_batch",
        "restore_verdict": "self_check_pass",
        "estimated_edge": 10.0,
        "metadata": {
            "kind": "algorithm_autoresearch_experiment",
            "source": "algorithm_autoresearch",
            "recipe": "agent_algorithm_autoresearch",
            "locality_pass": True,
            "restore_pass": True,
            "holdout_required": True,
            "holdout_round_aware": {"holdout_pass": True},
            "round_aware": {"verdict": "self_check_pass"},
            "fresh_metrics": {"min_median_total_pnl_delta": 1.0, "min_q1_total_pnl_delta": 1.0},
        },
    }
    calibration = _validate_official_promotion_calibration(
        {
            "promotion_floors": {
                "median_profit_min": 5000.0,
                "q1_like_profit_min": 4000.0,
                "min_profit_min": 3000.0,
                "median_max_drawdown_delta_max": 0.0,
                "median_profit_delta_min": 0.0,
                "q1_like_profit_delta_min": 0.0,
            },
            "round_promotion_floors": {
                "ROUND_4": {
                    "promotion_floors": {
                        "median_profit_min": 0.0,
                        "q1_like_profit_min": 0.0,
                        "min_profit_min": 0.0,
                        "median_max_drawdown_delta_max": 0.0,
                        "median_profit_delta_min": 0.0,
                        "q1_like_profit_delta_min": 0.0,
                    },
                    "require_baseline_delta": True,
                    "require_official_fill_posterior": True,
                }
            },
        },
        source_path=Path("calibration.json"),
    )
    official = {
        "round": "ROUND_4",
        "median_profit": 10000.0,
        "q1_like_profit": 10000.0,
        "min_profit": 10000.0,
        "identity_guard": {"checked": True},
        "official_artifact_identity": {
            "checked": True,
            "allow_unverified": False,
            "missing_identity_run_count": 0,
            "observed_count": 1,
        },
    }

    blocked = evaluate_promotion(candidate, official, calibration, round_name="ROUND_4")
    official.update(
        {
            "median_profit_delta_vs_baseline": 8.0,
            "q1_like_profit_delta_vs_baseline": 8.0,
            "median_max_drawdown_delta_vs_baseline": 0.0,
            "official_fill_posterior": {"submitted_qty": 10.0, "filled_qty": 2.0},
        }
    )
    passed = evaluate_promotion(candidate, official, calibration, round_name="ROUND_4")

    assert blocked["decision"] != "promote"
    assert blocked["checks"]["official_requires_baseline_delta"] is True
    assert blocked["checks"]["official_requires_fill_posterior"] is True
    assert blocked["checks"]["official_pass"] is False
    assert "official_gate_fail" in blocked["reasons"]
    assert passed["decision"] == "promote"
    assert passed["checks"]["official_fill_posterior_pass"] is True


def test_dataset_scope_exposes_discovery_and_holdout_days() -> None:
    dataset_scope = PUBLIC_TOOL_SCHEMAS["start_or_resume_session"]["input_schema"]["properties"]["dataset_scope"]
    properties = dataset_scope["properties"]

    assert "discovery_days" in properties
    assert "holdout_days" in properties


def test_alpha_autoresearch_schema_exposes_fixed_budget_oos_loop() -> None:
    schema = PUBLIC_TOOL_SCHEMAS["run_alpha_autoresearch_loop"]["input_schema"]
    properties = schema["properties"]

    assert schema["required"] == ["session_id"]
    assert properties["iteration_runtime_ms"]["type"] == ["integer", "null"]
    assert properties["approval_mode"]["default"] == "auto"
    assert "run_round3_replay_batch" in properties
    assert "run_round4_replay_batch" in properties
    assert "market_trade_lag" in properties
    assert "run_algorithm_experiments" in properties
    assert "continuous_agent_autoresearch" in properties
    assert "agent_recipes" in properties
    assert "research_program" in properties
    assert "algorithm_experiment_max_experiments" in properties
    assert "algorithm_experiment_fixed_time_budget_seconds" in properties
    assert "queue_shares" in properties
    assert "detach" in properties
    assert "no_frontier_change_stop_count" in properties
    assert "repeated_cache_stop_count" in properties
    assert "empty_generated_labels_stop_count" in properties
    assert "stale_operation_timeout_seconds" in properties
    assert "trader_data_internal_safety_threshold" in properties


def test_cache_observability_schema_exposes_budget_guard() -> None:
    properties = PUBLIC_TOOL_SCHEMAS["report_cache_observability"]["input_schema"]["properties"]

    assert "budget_seconds" in properties
    assert "force_expensive_scan" in properties


def test_request_patch_plan_schema_accepts_candidate_label() -> None:
    schema = PUBLIC_TOOL_SCHEMAS["request_patch_plan"]["input_schema"]
    properties = schema["properties"]

    assert schema["required"] == ["session_id"]
    assert properties["candidate_id"]["type"] == ["string", "null"]
    assert properties["candidate_label"]["type"] == ["string", "null"]


def test_cache_observability_budget_guard_skips_expensive_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("cache_observability_budget_guard"))
    calls = {"count": 0}

    def expensive_scan(**_kwargs):
        calls["count"] += 1
        return {"full_scan": True}

    monkeypatch.setattr(service, "_build_cache_observability_report", expensive_scan)

    guarded = service.report_cache_observability({"limit": 5, "budget_seconds": 3600})
    forced = service.report_cache_observability(
        {"limit": 5, "budget_seconds": 3600, "force_expensive_scan": True}
    )

    assert guarded["skipped_due_to_budget"] is True
    assert "preflight_eval_cache" in guarded["safe_alternatives"]
    assert forced["full_scan"] is True
    assert calls["count"] == 1


def test_algorithm_autoresearch_experiment_schema_exposes_bounded_controls() -> None:
    schema = PUBLIC_TOOL_SCHEMAS["run_algorithm_autoresearch_experiments"]["input_schema"]
    properties = schema["properties"]

    assert properties["rounds"]["default"] == [3, 4]
    assert properties["max_experiments"]["default"] == 6
    assert properties["max_total_runtime_seconds"]["default"] == 180.0
    assert "per_experiment_timeout_seconds" in properties
    assert "market_trade_lag" in properties
    assert "materialize_only" in properties
    assert "agent_recipes" in properties
    assert "research_program" in properties
    assert "fixed_time_budget_seconds" in properties
    assert "trader_data_internal_safety_threshold" in properties
    assert "detach" in properties
    assert "stale_operation_timeout_seconds" in properties


def test_round4_tool_schemas_expose_counterparty_replay_controls() -> None:
    continue_properties = PUBLIC_TOOL_SCHEMAS["continue_session"]["input_schema"]["properties"]
    round3_properties = PUBLIC_TOOL_SCHEMAS["run_round3_replay_batch"]["input_schema"]["properties"]
    replay_properties = PUBLIC_TOOL_SCHEMAS["run_round4_replay_batch"]["input_schema"]["properties"]
    ablate_properties = PUBLIC_TOOL_SCHEMAS["ablate_candidate"]["input_schema"]["properties"]
    dataset_scope = PUBLIC_TOOL_SCHEMAS["start_or_resume_session"]["input_schema"]["properties"]["dataset_scope"]

    assert "run_round4_replay_batch" in continue_properties
    assert "market_trade_lag" in continue_properties
    assert "deep_pair_proxy_fills" in continue_properties
    assert "stale_operation_timeout_seconds" in continue_properties
    assert "trader_data_internal_safety_threshold" in continue_properties
    assert dataset_scope["properties"]["round"]["description"].endswith("1, 2, 3, 4, or 5.")
    assert "timestamp_max" in round3_properties
    assert "candidate_labels" in round3_properties
    assert "response_mode" in round3_properties
    assert "trader_data_internal_safety_threshold" in round3_properties
    assert replay_properties["days"]["default"] == [1, 2, 3]
    assert replay_properties["queue_shares"]["default"] == [0.0, 0.25, 0.50]
    assert "timestamp_max" in replay_properties
    assert "candidate_labels" in replay_properties
    assert "market_trade_lag" in replay_properties
    official_record = continue_properties["official_result_records"]["items"]["properties"]
    record_properties = PUBLIC_TOOL_SCHEMAS["record_official_batch"]["input_schema"]["properties"]
    ingest_record = PUBLIC_TOOL_SCHEMAS["ingest_official_results"]["input_schema"]["properties"]["records"]["items"]["properties"]
    assert "expected_candidate_canonical_source_hash" in official_record
    assert "expected_candidate_canonical_source_hash" in record_properties
    assert "expected_candidate_canonical_source_hash" in ingest_record
    assert "response_mode" in replay_properties
    assert "trader_data_internal_safety_threshold" in replay_properties
    assert "timeout_seconds" in ablate_properties


def test_round5_tool_schema_and_official_root_are_public() -> None:
    service = service_for_tmp(make_work_dir("round5_schema"))
    session = service.store.create(
        objective="round5 factor residuals",
        products=["PEBBLES_XL"],
        dataset_scope={"round": "ROUND_5"},
    )

    assert "run_round5_replay_batch" in PUBLIC_TOOL_SCHEMAS
    assert PUBLIC_TOOL_SCHEMAS["run_round5_replay_batch"]["input_schema"]["properties"]["days"]["default"] == [2, 3, 4]
    assert "detach" in PUBLIC_TOOL_SCHEMAS["run_round5_replay_batch"]["input_schema"]["properties"]
    assert "stale_operation_timeout_seconds" in PUBLIC_TOOL_SCHEMAS["run_round5_replay_batch"]["input_schema"]["properties"]
    assert service._official_logs_root_for_session(session).name == "ROUND_5_TEST"
    assert service._algorithm_experiment_rounds(session, {}) == [5]


def test_status_and_cancel_tool_schemas_are_public() -> None:
    assert PUBLIC_TOOL_SCHEMAS["get_session_status"]["input_schema"]["properties"]["compact"]["type"] == [
        "boolean",
        "null",
    ]
    assert PUBLIC_TOOL_SCHEMAS["get_compact_session_status"]["input_schema"]["required"] == ["session_id"]
    assert "include_replay_rows" in PUBLIC_TOOL_SCHEMAS["get_compact_session_status"]["input_schema"]["properties"]
    assert PUBLIC_TOOL_SCHEMAS["cancel_session_operation"]["input_schema"]["required"] == ["session_id"]


def test_mcp_auto_detaches_alpha_loop_calls() -> None:
    server = StdioJsonRpcServer()
    captured = {}

    class FakeService:
        def dispatch(self, tool_name, arguments):
            captured["tool_name"] = tool_name
            captured["arguments"] = dict(arguments)
            return {"ok": True, "arguments": arguments}

    server.service = FakeService()
    response = server._handle_tool_call(
        1,
        {
            "name": "run_alpha_autoresearch_loop",
            "arguments": {"session_id": "abc123", "max_iterations": 2},
        },
    )

    assert response["result"]["isError"] is False
    assert captured["tool_name"] == "run_alpha_autoresearch_loop"
    assert captured["arguments"]["detach"] is True

    response = server._handle_tool_call(
        2,
        {
            "name": "run_algorithm_autoresearch_experiments",
            "arguments": {"session_id": "abc123", "max_experiments": 1},
        },
    )

    assert response["result"]["isError"] is False
    assert captured["tool_name"] == "run_algorithm_autoresearch_experiments"
    assert captured["arguments"]["detach"] is True

    response = server._handle_tool_call(
        3,
        {
            "name": "run_round5_replay_batch",
            "arguments": {
                "session_id": "abc123",
                "candidate_labels": ["r5_a", "r5_b"],
                "queue_shares": [0.25],
                "include_taker": False,
                "include_day4_q25": False,
            },
        },
    )

    assert response["result"]["isError"] is False
    assert captured["tool_name"] == "run_round5_replay_batch"
    assert captured["arguments"]["detach"] is True


def test_cli_auto_detaches_bulky_payloads() -> None:
    algorithm_payload = {
        "session_id": "abc123",
        "max_experiments": 1,
        "agent_recipes": [{"label": "full source", "source": "x" * 13000}],
    }
    round5_payload = {
        "session_id": "abc123",
        "candidate_labels": ["r5_a", "r5_b"],
        "queue_shares": [0.25],
        "include_taker": False,
        "include_day4_q25": False,
    }

    detached_algorithm = research_cli.apply_cli_auto_detach(
        "run_algorithm_autoresearch_experiments",
        algorithm_payload,
    )
    detached_round5 = research_cli.apply_cli_auto_detach("run_round5_replay_batch", round5_payload)
    small_status = research_cli.apply_cli_auto_detach("get_session_status", {"session_id": "abc123"})

    assert detached_algorithm["detach"] is True
    assert detached_round5["detach"] is True
    assert "detach" not in algorithm_payload
    assert "detach" not in round5_payload
    assert "detach" not in small_status


def test_detached_response_includes_polling_guidance() -> None:
    work = make_work_dir("detached_polling")
    service = service_for_tmp(work)
    session = service.store.create(objective="polling", products=["VEV_4000"])
    output_path = service.store.artifact_dir(session.session_id) / "output.json"
    operation = service._begin_operation(
        session,
        tool_name="run_algorithm_autoresearch_experiments",
        payload={"session_id": session.session_id},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_poll",
        output_path=output_path,
    )

    response = service._detached_operation_response(session, operation)

    assert response["next_action"] == "get_session_status"
    assert response["polling"]["status_tool"] == "get_compact_session_status"
    assert response["polling"]["status_payload"] == {"session_id": session.session_id}
    assert response["polling"]["output_path"] == str(output_path)
    assert "before retrying" in response["polling"]["retry_rule"]


def test_cancel_session_operation_writes_token_and_checkpoint_stops() -> None:
    work = make_work_dir("cancel_operation")
    service = service_for_tmp(work)
    session = service.store.create(objective="cancel", products=["VEV_4000"])
    cancel_path = service.store.artifact_dir(session.session_id) / "cancel.json"
    output_path = service.store.artifact_dir(session.session_id) / "output.json"
    operation = service._begin_operation(
        session,
        tool_name="run_alpha_autoresearch_loop",
        payload={"session_id": session.session_id, "_cancel_path": str(cancel_path)},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_cancel",
        output_path=output_path,
    )

    result = service.cancel_session_operation(
        {"session_id": session.session_id, "operation_id": operation["operation_id"], "reason": "test stop"}
    )
    reloaded = service.store.load(session.session_id)

    assert result["cancel_requested"] is True
    assert cancel_path.exists()
    assert reloaded.evidence_snapshots["active_operation"]["cancel_requested"] is True
    with pytest.raises(OperationCancelled, match="test stop"):
        service._checkpoint_operation(reloaded, operation, phase="next", summary="next", step_index=1)


def test_compact_status_reflects_fallback_cancel_token_for_old_detached_op() -> None:
    work = make_work_dir("old_cancel_operation")
    service = service_for_tmp(work)
    session = service.store.create(objective="old cancel", products=["VEV_4000"])
    artifact_dir = service.store.artifact_dir(session.session_id)
    output_path = artifact_dir / "output.json"
    operation = service._begin_operation(
        session,
        tool_name="run_alpha_autoresearch_loop",
        payload={"session_id": session.session_id, "stale_operation_timeout_seconds": 999999999},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_old_cancel",
        output_path=output_path,
    )
    operation.pop("cancel_path", None)
    session.evidence_snapshots["active_operation"] = operation
    service.store.save(session)
    (artifact_dir / "op_old_cancel_cancel.json").write_text(
        json.dumps(
            {
                "session_id": session.session_id,
                "operation_id": "op_old_cancel",
                "reason": "old stop",
                "requested_at": "2026-04-27T04:10:45+00:00",
            }
        )
    )
    output_path.write_text(
        json.dumps(
            {
                "status": "running",
                "phase": "round4_replay",
                "summary": "still running",
                "updated_at": "2026-04-27T04:11:00+00:00",
            }
        )
    )

    compact = service.get_compact_session_status({"session_id": session.session_id})
    active = compact["active_operation"]

    assert active["status"] == "running"
    assert active["phase"] == "cancel_requested"
    assert active["cancel_requested"] is True
    assert active["cancel_reason"] == "old stop"
    assert active["cancel_path"].endswith("op_old_cancel_cancel.json")


def test_compact_status_active_operation_is_progress_only() -> None:
    work = make_work_dir("compact_active_operation_progress")
    service = service_for_tmp(work)
    session = service.store.create(objective="compact op", products=["VEV_4000"])
    output_path = service.store.artifact_dir(session.session_id) / "output.json"
    operation = service._begin_operation(
        session,
        tool_name="run_algorithm_autoresearch_experiments",
        payload={"session_id": session.session_id, "stale_operation_timeout_seconds": 999999},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_progress",
        output_path=output_path,
    )
    operation["candidate_selection_plan"] = {"labels": ["x"] * 100}
    operation["eval_cache_preflight"] = {"rows": ["x"] * 100}
    operation["preflight_diff"] = {"rows": ["x"] * 100}
    operation["progress"] = {"variant_index": 1, "variant_count": 2}
    session.evidence_snapshots["active_operation"] = operation
    service.store.save(session)

    compact = service.get_compact_session_status({"session_id": session.session_id})
    active = compact["active_operation"]

    assert active["operation_id"] == "op_progress"
    assert active["progress"] == {"variant_index": 1, "variant_count": 2}
    assert compact["active_operation_progress"] == active
    assert "candidate_selection_plan" not in active
    assert "eval_cache_preflight" not in active
    assert "preflight_diff" not in active


def test_refresh_marks_detached_operation_stale() -> None:
    work = make_work_dir("stale_operation")
    service = service_for_tmp(work)
    session = service.store.create(objective="stale", products=["VEV_4000"])
    output_path = service.store.artifact_dir(session.session_id) / "output.json"
    service._begin_operation(
        session,
        tool_name="run_alpha_autoresearch_loop",
        payload={"session_id": session.session_id, "stale_operation_timeout_seconds": 1},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_stale",
        output_path=output_path,
    )
    output_path.write_text(
        json.dumps(
            {
                "status": "running",
                "phase": "alpha_iteration",
                "summary": "old heartbeat",
                "updated_at": "2000-01-01T00:00:00+00:00",
            }
        )
    )

    compact = service.get_compact_session_status({"session_id": session.session_id})

    assert compact["active_operation"]["status"] == "failed"
    assert compact["active_operation"]["phase"] == "stale"
    assert compact["active_operation"]["stale_reason"] == "heartbeat_timeout"


def test_refresh_reconciles_completed_round5_sweep_artifact() -> None:
    work = make_work_dir("round5_replay_reconcile")
    service = service_for_tmp(work)
    session = service.store.create(objective="round5 stale", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    artifact_dir = service.store.artifact_dir(session.session_id)
    output_path = artifact_dir / "output.json"
    operation = service._begin_operation(
        session,
        tool_name="continue_session",
        payload={"session_id": session.session_id, "stale_operation_timeout_seconds": 999999},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_round5",
        output_path=output_path,
    )
    output_path.write_text(
        json.dumps(
            {
                "status": "running",
                "phase": "round5_replay",
                "summary": "old running output",
                "updated_at": operation["started_at"],
                "progress": {"replay_round": "ROUND_5"},
                "cancel_requested": True,
            }
        )
    )
    sweep_path = artifact_dir / "round5_replay_candidate_sweep_done.json"
    report = {
        "batch_kind": "round5_replay_candidate_sweep",
        "status": "completed",
        "candidate_labels": ["r5_pass"],
        "candidate_count": 1,
        "completed_candidate_labels": ["r5_pass"],
        "completed_candidate_count": 1,
        "candidate_reports": [],
        "candidate_metric_summaries": [{"candidate_label": "r5_pass", "pass": True, "hard_safety_pass": True}],
        "pass_count": 1,
        "response_mode": "compact",
        "replay_fingerprint": "r5-fingerprint",
        "summary": "Round 5 replay swept 1 candidate labels; pass_count=1.",
        "generated_at": operation["started_at"],
    }
    sweep_path.write_text(json.dumps(report))
    reloaded = service.store.load(session.session_id)
    reloaded.evidence_snapshots["round5_replay_candidates"] = {
        "artifact_path": str(sweep_path),
        "artifact_paths": {"round5_replay_candidates": str(sweep_path)},
        "status": "completed",
        "candidate_labels": ["r5_pass"],
        "candidate_count": 1,
        "completed_candidate_labels": ["r5_pass"],
        "completed_candidate_count": 1,
        "candidate_metric_summaries": [{"candidate_label": "r5_pass", "pass": True, "hard_safety_pass": True}],
        "pass_count": 1,
        "response_mode": "compact",
        "replay_fingerprint": "r5-fingerprint",
        "summary": report["summary"],
        "generated_at": operation["started_at"],
        "updated_at": operation["started_at"],
    }
    service.store.save(reloaded)

    compact = service.get_compact_session_status({"session_id": session.session_id})

    assert compact["active_operation"]["status"] == "completed"
    assert compact["active_operation"]["phase"] == "done"
    assert compact["active_operation"]["reconciled_from_artifact_path"] == str(sweep_path)
    assert compact["replay"]["round5_replay_sweep_count"] == 1
    assert compact["replay"]["evaluated_unique_replay_labels"] == ["r5_pass"]


def test_refresh_reconciles_completed_round5_sweep_without_worker_output() -> None:
    work = make_work_dir("round5_replay_reconcile_no_output")
    service = service_for_tmp(work)
    session = service.store.create(objective="round5 no output", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    artifact_dir = service.store.artifact_dir(session.session_id)
    missing_output_path = artifact_dir / "missing_output.json"
    operation = service._begin_operation(
        session,
        tool_name="run_round5_replay_batch",
        payload={"session_id": session.session_id, "stale_operation_timeout_seconds": 999999},
        fingerprint="fingerprint",
        detached=True,
        operation_id="op_round5_no_output",
        output_path=missing_output_path,
    )
    sweep_path = artifact_dir / "round5_replay_candidate_sweep_done.json"
    report = {
        "batch_kind": "round5_replay_candidate_sweep",
        "status": "completed",
        "candidate_labels": ["r5_pass"],
        "candidate_count": 1,
        "completed_candidate_labels": ["r5_pass"],
        "completed_candidate_count": 1,
        "candidate_reports": [],
        "candidate_metric_summaries": [{"candidate_label": "r5_pass", "pass": True, "hard_safety_pass": True}],
        "pass_count": 1,
        "response_mode": "compact",
        "replay_fingerprint": "r5-fingerprint",
        "summary": "Round 5 replay swept 1 candidate labels; pass_count=1.",
        "generated_at": operation["started_at"],
    }
    sweep_path.write_text(json.dumps(report))

    compact = service.get_compact_session_status({"session_id": session.session_id})

    assert compact["active_operation"]["status"] == "completed"
    assert compact["active_operation"]["reconciled_from_artifact_path"] == str(sweep_path)
    assert compact["replay"]["round5_replay_sweep_count"] == 1


def test_direct_round5_multilabel_batch_persists_completed_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("round5_direct_multilabel")
    service = service_for_tmp(work)
    session = service.store.create(objective="direct round5", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    service.candidate_registry["r5_label"] = CandidateSpec(
        label="r5_label",
        path=str(Path("algorithm.py").resolve()),
        thesis="r5",
        kind="algorithm_autoresearch_experiment",
        product_family="round5",
        source="test",
    )

    def fake_run_command(command, timeout_seconds):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": 10.0,
                        "max_day_drawdown": 1.0,
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.1,
                        "limit_violations": 0.0,
                        "max_trader_data_len": 0,
                        "product_pnl": {"ROBOT_DISHES": 1.0},
                        "product_max_drawdown": {"ROBOT_DISHES": 1.0},
                        "max_abs_position": {"ROBOT_DISHES": 0},
                        "fill_qty": {"ROBOT_DISHES": 1.0},
                        "end_position": {"ROBOT_DISHES": 0},
                        "end_position_abs_sum": {"ROBOT_DISHES": 0.0},
                        "end_position_day_count": {"ROBOT_DISHES": 0},
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)

    result = service.run_round5_replay_batch(
        {
            "session_id": session.session_id,
            "candidate_labels": ["r5_label"],
            "days": [4],
            "queue_shares": [],
            "include_taker": False,
            "include_day4_q25": True,
            "response_mode": "artifact_only",
            "timeout_seconds": 1,
        }
    )
    reloaded = service.store.load(session.session_id)

    assert result["operation"]["status"] == "completed"
    assert reloaded.evidence_snapshots["active_operation"]["status"] == "completed"
    assert reloaded.evidence_snapshots["round5_replay_candidates"]["status"] == "completed"
    assert reloaded.evidence_snapshots["session_metrics"]["replay"]["round5_replay_sweep_count"] == 1


def test_round5_multilabel_batch_can_detach_for_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("round5_detach_multilabel")
    service = service_for_tmp(work)
    session = service.store.create(objective="detached round5", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    captured = {}

    def fake_start_detached(active_session, *, tool_name, payload, fingerprint):
        captured["session_id"] = active_session.session_id
        captured["tool_name"] = tool_name
        captured["payload"] = dict(payload)
        captured["fingerprint"] = fingerprint
        return {
            "session_id": active_session.session_id,
            "detached": True,
            "operation": {"tool_name": tool_name, "status": "running"},
            "polling": {"status_tool": "get_compact_session_status"},
        }

    monkeypatch.setattr(service, "_start_detached_operation", fake_start_detached)

    result = service.run_round5_replay_batch(
        {
            "session_id": session.session_id,
            "candidate_labels": ["r5_label"],
            "detach": True,
            "response_mode": "artifact_only",
        }
    )

    assert result["detached"] is True
    assert result["polling"]["status_tool"] == "get_compact_session_status"
    assert captured["tool_name"] == "run_round5_replay_batch"
    assert captured["payload"]["detach"] is True


def test_round5_single_candidate_batch_can_detach_for_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("round5_detach_single")
    service = service_for_tmp(work)
    session = service.store.create(objective="detached round5 single", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})
    captured = {}

    def fake_start_detached(active_session, *, tool_name, payload, fingerprint):
        captured["tool_name"] = tool_name
        captured["payload"] = dict(payload)
        return {
            "session_id": active_session.session_id,
            "detached": True,
            "operation": {"tool_name": tool_name, "status": "running"},
            "polling": {"status_tool": "get_compact_session_status"},
        }

    monkeypatch.setattr(service, "_start_detached_operation", fake_start_detached)

    result = service.run_round5_replay_batch(
        {
            "session_id": session.session_id,
            "candidate_path": "algorithm.py",
            "detach": True,
            "response_mode": "artifact_only",
        }
    )

    assert result["detached"] is True
    assert captured["tool_name"] == "run_round5_replay_batch"
    assert captured["payload"]["candidate_path"] == "algorithm.py"


def test_alpha_autoresearch_policy_defaults_round2_oos_scope() -> None:
    work = make_work_dir("alpha_policy")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="alpha loop",
        products=["ASH_COATED_OSMIUM"],
    )

    policy = service._prepare_alpha_autoresearch_policy(
        session,
        {"iteration_runtime_ms": 120000, "candidate_batch_size": 3, "max_iterations": 2},
    )
    reloaded = service.store.load(session.session_id)

    assert policy["fixed_iteration_runtime_ms"] == 120000
    assert policy["holdout_lockbox"] is True
    assert reloaded.max_candidates_per_batch == 3
    assert reloaded.dataset_scope["round"] == "ROUND_2"
    assert reloaded.dataset_scope["discovery_days"] == ["day_-1", "day_0"]
    assert reloaded.dataset_scope["holdout_days"] == ["day_1"]


def test_alpha_autoresearch_policy_defaults_round4_counterparty_scope() -> None:
    work = make_work_dir("alpha_policy_round4")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="ROUND_4 counterparty alpha loop",
        products=["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT", "VEV_4000"],
    )

    policy = service._prepare_alpha_autoresearch_policy(
        session,
        {"iteration_runtime_ms": 120000, "candidate_batch_size": 3, "max_iterations": 2},
    )
    reloaded = service.store.load(session.session_id)

    assert policy["round"] == "ROUND_4"
    assert policy["round4_replay_gate_required"] is True
    assert policy["round4_counterparty_policy"]["policy_kind"] == "round4_counterparty_identity_v1"
    assert reloaded.dataset_scope["round"] == "ROUND_4"
    assert reloaded.dataset_scope["discovery_days"] == ["day_1", "day_2"]
    assert reloaded.dataset_scope["holdout_days"] == ["day_3"]
    assert "defaulted_empty_round_to_round4_for_counterparty_objective" in policy["scope_notes"]


def test_dataset_scope_round_normalizes_round4_tokens() -> None:
    service = service_for_tmp(make_work_dir("round4_scope"))
    numeric = service.store.create(objective="r4", products=["VEV_4000"], dataset_scope={"round": 4})
    compact = service.store.create(objective="r4", products=["VEV_4000"], dataset_scope={"round": "round4"})

    assert service._dataset_scope_round(numeric) == "ROUND_4"
    assert service._dataset_scope_round(compact) == "ROUND_4"


def test_alpha_autoresearch_loop_records_keep_artifact(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("alpha_loop")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="alpha loop",
        products=["ASH_COATED_OSMIUM"],
    )

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        assert operation["tool_name"] == "run_alpha_autoresearch_loop"
        active.candidate_frontier = [
            CandidateRecord(
                candidate_id="cand_alpha",
                label="alpha_candidate",
                name="alpha candidate",
                hypothesis="portable alpha",
                candidate_path=str(work / "alpha_candidate.py"),
                kind="candidate",
                suite_verdict="eligible_for_official_batch",
                restore_verdict="self_check_pass",
                estimated_edge=12.0,
                diversification_score=1.0,
                confidence=0.8,
                main_risks=[],
                evidence_summary="fake robust evidence",
                metadata={
                    "product_family": "osmium",
                    "locality_pass": True,
                    "restore_pass": True,
                    "fresh_metrics": {
                        "min_median_total_pnl_delta": 12.0,
                        "min_q1_total_pnl_delta": 7.0,
                        "worst_median_max_drawdown_delta": 0.0,
                    },
                    "round_aware": {"verdict": "portable_upgrade"},
                    "holdout_required": True,
                    "holdout_round_aware": {"holdout_pass": True},
                    "promotion": {"decision": "wait_official"},
                    "trust_vetoes": [],
                    "history": {},
                },
            )
        ]
        active.status = "paused"
        active.next_action = "continue_session"
        active.last_summary = "fake continuation"
        service.store.save(active)
        assert payload["evaluate_latest_synthesized_only"] is True
        assert payload["run_round_aware"] is True
        return {
            "session_id": active.session_id,
            "status": "paused",
            "summary": active.last_summary,
            "next_action": active.next_action,
        }

    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "iteration_runtime_ms": 120000,
            "candidate_batch_size": 2,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    reloaded = service.store.load(session.session_id)

    assert result["iteration_count"] == 1
    assert result["best_candidate"]["label"] == "alpha_candidate"
    assert artifact["iterations"][0]["status"] == "keep"
    assert artifact["policy"]["holdout_lockbox"] is True
    assert reloaded.evidence_snapshots["alpha_autoresearch_loop"]["artifact_path"] == result["artifact_path"]
    assert reloaded.evidence_snapshots["active_operation"]["tool_name"] == "run_alpha_autoresearch_loop"
    assert reloaded.evidence_snapshots["active_operation"]["status"] == "completed"


def test_alpha_autoresearch_round4_bypasses_legacy_eval_and_runs_counterparty_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_loop_round4")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 counterparty alpha loop",
        products=["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT", "VEV_4000"],
    )
    replay_payloads = []

    def fail_legacy(*_args, **_kwargs):
        raise AssertionError("legacy Round 1/2 eval path used for Round 4")

    def fake_replay(payload: dict) -> dict:
        replay_payloads.append(payload)
        active = service.store.load(payload["session_id"])
        active.evidence_snapshots["round4_replay_batch"] = {
            "candidate_label": payload["candidate_labels"][0],
            "gate": {
                "pass": True,
                "hard_safety_pass": True,
                "checks": {"counterparty_tags_present": True, "market_trades_lagged": True},
            },
            "summary": "fake Round 4 replay pass",
        }
        service.store.save(active)
        return {"summary": "fake Round 4 replay pass", "gate": active.evidence_snapshots["round4_replay_batch"]["gate"]}

    def fake_synthesize(active, _payload: dict) -> str:
        service.candidate_registry = {
            "round4_fake_candidate": CandidateSpec(
                label="round4_fake_candidate",
                path=str(Path("algorithm.py").resolve()),
                thesis="fake",
                kind="round4",
                product_family="round4",
                source="test",
            )
        }
        active.generated_batches.append(
            {
                "batch_id": "round4_synth_001",
                "candidate_labels": ["round4_fake_candidate"],
                "eligible_candidate_labels": ["round4_fake_candidate"],
                "proposals": [{"label": "round4_fake_candidate"}],
            }
        )
        service.store.save(active)
        return "fake Round 4 synthesis"

    monkeypatch.setattr(service, "_run_idea_library_refresh", fail_legacy)
    monkeypatch.setattr(service, "_run_round_aware_batch", fail_legacy)
    monkeypatch.setattr(service, "continue_session", fail_legacy)
    monkeypatch.setattr(service, "_maybe_auto_synthesize", fake_synthesize)
    monkeypatch.setattr(service, "run_round4_replay_batch", fake_replay)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "iteration_runtime_ms": 120000,
            "run_round4_replay_batch": True,
            "run_algorithm_experiments": False,
        }
    )

    assert replay_payloads
    assert replay_payloads[0]["market_trade_lag"] == 1
    assert replay_payloads[0]["response_mode"] == "artifact_only"
    assert replay_payloads[0]["candidate_labels"] == ["round4_fake_candidate"]
    assert "candidate_path" not in replay_payloads[0]
    assert result["best_candidate"]["kind"] == "round4_counterparty_replay_candidate"
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    assert artifact["iterations"][0]["status"] == "keep"
    assert result["policy"]["round"] == "ROUND_4"


def test_alpha_round4_repeated_replay_labels_trip_no_frontier_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_round4_replay_novelty")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 replay novelty",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    replay_payloads = []
    service.candidate_registry = {
        "round4_repeat": CandidateSpec(
            label="round4_repeat",
            path=str(Path("algorithm.py").resolve()),
            thesis="repeat",
            kind="round4",
            product_family="round4",
            source="test",
        )
    }

    def fake_synthesize(active, _payload: dict) -> str:
        service.candidate_registry["round4_repeat"] = CandidateSpec(
            label="round4_repeat",
            path=str(Path("algorithm.py").resolve()),
            thesis="repeat",
            kind="round4",
            product_family="round4",
            source="test",
        )
        active.generated_batches.append(
            {
                "batch_id": f"round4_synth_{len(active.generated_batches) + 1:03d}",
                "candidate_labels": ["round4_repeat"],
                "eligible_candidate_labels": ["round4_repeat"],
                "proposals": [{"label": "round4_repeat"}],
            }
        )
        service.store.save(active)
        return "same Round 4 synthesis"

    def fake_replay(payload: dict) -> dict:
        replay_payloads.append(payload)
        active = service.store.load(payload["session_id"])
        fingerprint = service._replay_sweep_fingerprint("round4", payload["candidate_labels"], payload)
        active.evidence_snapshots["round4_replay_candidates"] = {
            "candidate_labels": list(payload["candidate_labels"]),
            "candidate_count": len(payload["candidate_labels"]),
            "pass_count": len(payload["candidate_labels"]),
            "response_mode": payload.get("response_mode"),
            "replay_fingerprint": fingerprint,
            "summary": "fake repeat replay",
            "generated_at": "2026-04-27T00:00:00+00:00",
        }
        active.evidence_snapshots["round4_replay_batch"] = {
            "candidate_label": payload["candidate_labels"][0],
            "gate": {"pass": True, "hard_safety_pass": True},
            "response_mode": payload.get("response_mode"),
            "summary": "fake repeat replay",
        }
        service.store.save(active)
        return {"summary": "fake repeat replay", "candidate_count": len(payload["candidate_labels"])}

    monkeypatch.setattr(service, "_maybe_auto_synthesize", fake_synthesize)
    monkeypatch.setattr(service, "run_round4_replay_batch", fake_replay)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 3,
            "run_algorithm_experiments": False,
            "run_round4_replay_batch": True,
            "no_frontier_change_stop_count": 1,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert len(replay_payloads) == 2
    assert all(payload["response_mode"] == "artifact_only" for payload in replay_payloads)
    assert result["stopped_reason"] == "no_frontier_change"
    assert artifact["iterations"][0]["replay_label_set_changed"] is True
    assert artifact["iterations"][0]["frontier_changed"] is True
    assert artifact["iterations"][1]["replay_label_set_changed"] is False
    assert artifact["iterations"][1]["frontier_changed"] is False
    assert artifact["iterations"][1]["no_frontier_change_count"] == 1
    assert result["next_action"] == "expand_generator_recipes_or_parents"
    assert result["terminal_next_action"]["action"] == "expand_generator_recipes_or_parents"
    reloaded = service.store.load(session.session_id)
    assert reloaded.next_action == "expand_generator_recipes_or_parents"
    assert reloaded.evidence_snapshots["terminal_next_action"]["recommended_actions"]


def test_round4_alpha_frontier_filters_old_round12_candidates() -> None:
    work = make_work_dir("round4_frontier_scope")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 counterparty alpha",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    old_candidate = CandidateRecord(
        candidate_id="old_mixed",
        label="old_anchor_family",
        name="old anchor",
        hypothesis="old R1/R2 candidate",
        candidate_path=str(work / "old.py"),
        kind="candidate",
        suite_verdict="eligible_for_official_batch",
        restore_verdict="self_check_pass",
        estimated_edge=1000.0,
        diversification_score=1.0,
        confidence=0.99,
        main_risks=[],
        evidence_summary="old mixed evidence",
        metadata={
            "product_family": "mixed",
            "promotion": {"decision": "promote"},
            "round_aware": {"verdict": "portable_upgrade"},
            "trust_vetoes": [],
        },
    )
    round4_candidate = CandidateRecord(
        candidate_id="r4",
        label="round4_candidate",
        name="round4 candidate",
        hypothesis="round4 candidate",
        candidate_path=str(work / "r4.py"),
        kind="candidate",
        suite_verdict="eligible_for_official_batch",
        restore_verdict="self_check_pass",
        estimated_edge=1.0,
        diversification_score=1.0,
        confidence=0.5,
        main_risks=[],
        evidence_summary="round4 evidence",
        metadata={
            "product_family": "round4",
            "promotion": {"decision": "hold"},
            "round_aware": {"verdict": "portable_upgrade"},
            "trust_vetoes": [],
        },
    )
    session.candidate_frontier = [old_candidate, round4_candidate]

    state = service._alpha_autoresearch_frontier_state(session)

    assert state["candidate_count"] == 1
    assert state["best_candidate"]["label"] == "round4_candidate"
    assert state["best_candidate"]["product_family"] == "round4"


def test_algorithm_experiment_variant_materialization_is_deterministic() -> None:
    work = make_work_dir("algorithm_variant_deterministic")
    service = service_for_tmp(work)
    source = Path("algorithm.py").read_text()
    spec = service._algorithm_experiment_variant_specs(source)[0]

    first = service._algorithm_experiment_materialize_variant(source, spec, work / "first", batch_id="fixed")
    second = service._algorithm_experiment_materialize_variant(source, spec, work / "second", batch_id="fixed")

    assert Path(first["candidate_path"]).read_text() == Path(second["candidate_path"]).read_text()
    assert first["candidate_code_hash"] == second["candidate_code_hash"]
    assert preflight_candidate_path(Path(first["candidate_path"]))["status"] == "pass"


def test_algorithm_autoresearch_can_materialize_variants_without_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_materialize_only")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="direct algorithm variants",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("materialize_only should not run replay commands")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "variant_labels": ["deep_caps_tight"],
            "max_experiments": 1,
            "materialize_only": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "materialized_only"
    assert result["completed_variant_count"] == 0
    assert any("deep_caps_tight" in path for path in result["variant_paths"])
    assert artifact["materialize_only"] is True
    assert [item["variant_key"] for item in artifact["variants"]] == ["baseline_current", "deep_caps_tight"]

    with pytest.raises(ValueError, match="Unknown algorithm autoresearch variant_labels"):
        service.run_algorithm_autoresearch_experiments(
            {
                "session_id": session.session_id,
                "rounds": [4],
                "variant_labels": ["does_not_exist"],
                "materialize_only": True,
            }
        )


def test_algorithm_autoresearch_materializes_agent_unified_diff_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_materialize")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="agent authored recipe",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    source = Path("algorithm.py").read_text()
    mutated = source.replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1)
    patch = "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            mutated.splitlines(keepends=True),
            fromfile="algorithm.py",
            tofile="algorithm.py",
        )
    )

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("materialize_only should not run replay commands")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "include_baseline": False,
            "max_experiments": 1,
            "fixed_time_budget_seconds": 37,
            "research_program": "program.md: test a taker-probe ablation",
            "agent_recipes": [
                {
                    "label": "Disable taker probe",
                    "hypothesis": "Taker probe is paying too much spread.",
                    "unified_diff": patch,
                    "metadata": {"modifications": ["DEEP_TAKER_PROBE_TOTAL_LIMIT 4->0"]},
                }
            ],
            "materialize_only": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    variant_path = Path(result["variant_paths"][0])
    variant_source = variant_path.read_text()

    assert result["variant_count"] == 1
    assert artifact["autoresearch_loop_kind"] == "karpathy_single_file_fixed_budget_v1"
    assert artifact["agent_authored_recipe_count"] == 1
    assert artifact["fixed_time_budget_seconds"] == 37
    assert artifact["research_program"].startswith("program.md")
    assert artifact["variants"][0]["source_kind"] == "agent_unified_diff"
    assert artifact["variants"][0]["baseline_delta_available"] is False
    assert artifact["variants"][0]["improvement_vs_baseline"] is None
    assert artifact["variants"][0]["improvement_vs_baseline_unavailable_reason"] == "baseline_not_included"
    assert "improvement_vs_baseline=unavailable" in artifact["summary"]
    assert artifact["variants"][0]["ratchet_decision"] == "discard"
    assert "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0" in variant_source
    assert preflight_candidate_path(variant_path)["status"] == "pass"


def test_algorithm_autoresearch_unified_diff_line_drift_falls_back_to_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_diff_fallback")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="agent authored fallback",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    source = Path("algorithm.py").read_text()
    mutated = source.replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1)
    patch = "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            mutated.splitlines(keepends=True),
            fromfile="algorithm.py",
            tofile="algorithm.py",
        )
    )
    hunk_header = next(line for line in patch.splitlines() if line.startswith("@@"))
    drifted_patch = patch.replace(hunk_header, "@@ -1,7 +1,7 @@", 1)

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("materialize_only should not run replay commands")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "include_baseline": False,
            "max_experiments": 1,
            "agent_recipes": [
                {
                    "label": "Disable taker probe drifted",
                    "hypothesis": "Line-number drift should not skip an otherwise exact patch.",
                    "unified_diff": drifted_patch,
                }
            ],
            "materialize_only": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    variant_path = Path(result["variant_paths"][0])

    assert artifact["variants"][0]["source_kind"] == "agent_unified_diff_full_source_fallback"
    assert artifact["variants"][0]["agent_metadata"]["source_fallback"] == "search_apply_full_source"
    assert "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0" in variant_path.read_text()
    assert preflight_candidate_path(variant_path)["status"] == "pass"


def test_algorithm_autoresearch_prefers_source_when_recipe_also_has_diff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_source_plus_diff")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="agent authored source plus diff",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    source = Path("algorithm.py").read_text()
    mutated = source.replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1)

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("materialize_only should not run replay commands")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "include_baseline": False,
            "max_experiments": 1,
            "agent_recipes": [
                {
                    "label": "Full source with bad diff provenance",
                    "hypothesis": "Complex edits should use full source and ignore brittle diff context.",
                    "source": mutated,
                    "unified_diff": "--- algorithm.py\n+++ algorithm.py\n@@\n-bad\n+diff\n",
                }
            ],
            "materialize_only": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    variant_path = Path(result["variant_paths"][0])

    assert artifact["variants"][0]["source_kind"] == "agent_source"
    assert "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0" in variant_path.read_text()
    assert result["materialized_variant_count"] == 1


def test_algorithm_autoresearch_agent_recipe_fail_soft_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_fail_soft")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="agent authored fail soft",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    source = Path("algorithm.py").read_text()
    mutated = source.replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1)

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("materialize_only should not run replay commands")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "include_baseline": False,
            "max_experiments": 2,
            "fixed_time_budget_seconds": 30,
            "agent_recipes": [
                {
                    "label": "Good source recipe",
                    "hypothesis": "valid source should materialize",
                    "source": mutated,
                },
                {
                    "label": "Broken source recipe",
                    "hypothesis": "syntax error should not abort batch",
                    "source": "def broken(:\n    pass\n",
                },
            ],
            "materialize_only": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["variant_count"] == 2
    assert result["materialized_variant_count"] == 1
    assert result["error_variant_count"] == 1
    assert result["completed_variant_count"] == 0
    assert artifact["variant_status_counts"]["materialized_only"] == 1
    assert artifact["variant_status_counts"]["error"] == 1
    assert artifact["materialization_failures"][0]["variant_key"] == "broken_source_recipe"
    assert Path(result["variant_paths"][0]).exists()


def test_algorithm_autoresearch_bare_hunk_header_skips_without_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_bare_hunk")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="agent authored bare hunk",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )

    def fail_run_command(command, timeout_seconds):
        raise AssertionError("invalid agent diff should not run replay")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "include_baseline": True,
            "max_experiments": 1,
            "agent_recipes": [
                {
                    "label": "Bare hunk diff",
                    "hypothesis": "invalid bare hunk must be non-evidence",
                    "unified_diff": "--- algorithm.py\n+++ algorithm.py\n@@\n-DEEP_TAKER_PROBE_TOTAL_LIMIT = 4\n+DEEP_TAKER_PROBE_TOTAL_LIMIT = 0\n",
                }
            ],
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "no_materialized_agent_variants"
    assert result["completed_variant_count"] == 0
    assert result["error_variant_count"] == 0
    assert result["skipped_variant_count"] == 1
    assert "line-numbered" in artifact["materialization_failures"][0]["error"]


def test_algorithm_autoresearch_agent_recipe_validates_and_keeps_winner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_agent_recipe_keep")
    service = service_for_tmp(work)
    monkeypatch.setattr(
        "prosperity_research.service.generated_candidate_path_for_label",
        lambda label: work / "registered" / f"{label}.py",
    )
    session = service.store.create(
        objective="agent authored keep",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    source = Path("algorithm.py").read_text()
    mutated = source.replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1)
    timeouts = []

    def fake_run_command(command, timeout_seconds):
        timeouts.append(timeout_seconds)
        output_path = Path(command[command.index("--output") + 1])
        candidate_path = Path(command[command.index("--candidate") + 1])
        is_agent = "disable_taker_probe" in candidate_path.name
        is_holdout = command[command.index("--days") + 1 : command.index("--timestamp-max")] == ["3"]
        pnl = 18.0 if is_agent else 5.0
        if is_holdout:
            pnl -= 1.0
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": pnl,
                        "max_day_drawdown": 4.0 if is_agent else 9.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 1},
                        "product_pnl": {"VEV_4000": pnl},
                        "product_max_drawdown": {"VEV_4000": 4.0 if is_agent else 9.0},
                        "sharpe_proxy": 0.6 if is_agent else 0.1,
                        "sortino_proxy": 0.7 if is_agent else 0.2,
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "max_experiments": 1,
            "fixed_time_budget_seconds": 60,
            "agent_recipes": [
                {
                    "label": "Disable taker probe",
                    "hypothesis": "Agent-authored ablation should beat baseline in mocked replay.",
                    "source": mutated,
                }
            ],
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    reloaded = service.store.load(session.session_id)

    assert timeouts
    assert all(0 < timeout <= 60 for timeout in timeouts)
    assert result["best_variant"]["source_kind"] == "agent_source"
    assert result["best_variant"]["ratchet_decision"] == "keep"
    assert result["ratchet"]["best_decision"] == "keep"
    assert result["ratchet"]["kept_variant_count"] == 1
    assert result["registered_candidate_count"] == 1
    assert artifact["ratchet"]["best_variant_path"]
    assert artifact["registered_candidates"][0]["candidate_label"] == result["best_variant"]["label"]
    assert reloaded.next_action == "request_patch_plan"
    registered = result["registered_candidates"][0]
    label = registered["candidate_label"]
    assert label in service.candidate_registry
    assert Path(registered["candidate_path"]).exists()
    frontier = next(candidate for candidate in reloaded.candidate_frontier if candidate.label == label)
    assert frontier.metadata["promotion"]["decision"] == "wait_official"
    assert reloaded.generated_batches[-1]["candidate_labels"] == [label]

    bundle = service.generate_official_rerun_bundle(
        {"session_id": session.session_id, "limit": 1, "baseline_run_ids": ["498230"]}
    )

    assert bundle["candidate_count"] == 1
    assert bundle["candidates"][0]["candidate_label"] == label
    assert bundle["candidates"][0]["candidate_code_hash"] == registered["candidate_code_hash"]


def test_algorithm_autoresearch_equal_score_tie_breaker_prefers_tighter_candidate() -> None:
    service = service_for_tmp(make_work_dir("algorithm_tie_breaker"))
    wide = {
        "label": "wide",
        "status": "completed",
        "hard_gate_pass": True,
        "robust_score": 10.0,
        "holdout_final_total_pnl": 5.0,
        "tie_breaker": {
            "touched_cap_count": 3,
            "max_product_drawdown": 9.0,
            "official_fill_likelihood": 0.1,
            "diff_line_count": 22,
        },
    }
    tight = {
        **wide,
        "label": "tight",
        "tie_breaker": {
            "touched_cap_count": 1,
            "max_product_drawdown": 4.0,
            "official_fill_likelihood": 0.3,
            "diff_line_count": 8,
        },
    }

    assert service._algorithm_experiment_rank_key(tight) > service._algorithm_experiment_rank_key(wide)


def test_algorithm_autoresearch_equal_score_fewer_orders_is_kept() -> None:
    service = service_for_tmp(make_work_dir("algorithm_safer_equivalent"))
    baseline = {
        "label": "baseline_current",
        "variant_key": "baseline_current",
        "status": "completed",
        "hard_gate_pass": True,
        "robust_score": 100.0,
        "max_day_drawdown": 10.0,
        "tie_breaker": {"submitted_order_count": 200},
    }
    safer = {
        "label": "safer",
        "variant_key": "safer",
        "status": "completed",
        "hard_gate_pass": True,
        "robust_score": 100.0,
        "improvement_vs_baseline": 0.0,
        "max_day_drawdown": 10.0,
        "tie_breaker": {"submitted_order_count": 120},
    }

    decision = service._algorithm_experiment_ratchet_decision(safer, baseline)

    assert decision == "keep"
    assert safer["ratchet_keep_reason"] == "safer_equivalent_fewer_orders"


def test_run_algorithm_autoresearch_experiments_scores_metrics_and_persists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_experiment_batch")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 bounded algorithm autoresearch",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    commands = []

    def fake_run_command(command, timeout_seconds):
        commands.append((command, timeout_seconds))
        output_path = Path(command[command.index("--output") + 1])
        candidate_path = Path(command[command.index("--candidate") + 1])
        split = "holdout" if command[command.index("--days") + 1 : command.index("--timestamp-max")] in (["2"], ["3"]) else "discovery"
        is_tight = "deep_caps_tight" in candidate_path.name
        base_pnl = 5.0 if "baseline_current" in candidate_path.name or candidate_path.name == "algorithm.py" else 8.0
        pnl = 14.0 if is_tight else base_pnl
        if split == "holdout":
            pnl -= 1.0
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": pnl,
                        "max_day_drawdown": 6.0 if is_tight else 10.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 2},
                        "product_pnl": {"VEV_4000": pnl},
                        "product_max_drawdown": {"VEV_4000": 6.0 if is_tight else 10.0},
                        "sharpe_proxy": 0.4 if is_tight else 0.1,
                        "sortino_proxy": 0.5 if is_tight else 0.2,
                        "order_intent_summary": {},
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [3],
            "variant_labels": ["deep_caps_tight"],
            "max_experiments": 1,
            "max_total_runtime_seconds": 60,
            "per_experiment_timeout_seconds": 10,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())
    reloaded = service.store.load(session.session_id)

    assert len(commands) == 4
    assert result["best_variant"]["variant_key"] == "deep_caps_tight"
    assert result["best_variant"]["improvement_vs_baseline"] > 0
    assert result["best_variant"]["mean_sharpe_proxy"] > artifact["baseline_variant"]["mean_sharpe_proxy"]
    assert result["best_variant"]["holdout_pass"] is True
    assert reloaded.evidence_snapshots["algorithm_autoresearch_experiments"]["artifact_path"] == result["artifact_path"]
    assert reloaded.experiments[-1].experiment_kind == "algorithm_autoresearch_experiments"


def test_algorithm_autoresearch_suppresses_duplicate_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_experiment_dedup")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round3 bounded algorithm autoresearch",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
    )
    commands = []

    def fake_run_command(command, timeout_seconds):
        commands.append(command)
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": 3.0,
                        "max_day_drawdown": 4.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 1},
                        "product_pnl": {"VEV_4000": 3.0},
                        "product_max_drawdown": {"VEV_4000": 4.0},
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.2,
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)
    payload = {
        "session_id": session.session_id,
        "rounds": [3],
        "variant_labels": ["deep_caps_tight"],
        "max_experiments": 1,
        "max_total_runtime_seconds": 60,
        "per_experiment_timeout_seconds": 10,
        "queue_share": 0.25,
    }

    first = service.run_algorithm_autoresearch_experiments(payload)
    second = service.run_algorithm_autoresearch_experiments(dict(payload))

    assert len(commands) == 4
    assert second["dedup_status"] == "hit"
    assert second["artifact_path"] == first["artifact_path"]
    assert len(service.store.load(session.session_id).experiments) == 1

    service.run_algorithm_autoresearch_experiments({**payload, "queue_share": 0.5})
    assert len(commands) == 8


def test_algorithm_autoresearch_ranks_hard_gate_passes_above_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("algorithm_experiment_gate_rank")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 bounded algorithm autoresearch",
        products=["VEV_4000", "VEV_4500"],
        dataset_scope={"round": "ROUND_4"},
    )

    def fake_run_command(command, timeout_seconds):
        output_path = Path(command[command.index("--output") + 1])
        candidate_name = Path(command[command.index("--candidate") + 1]).name
        is_fail = "deep_caps_wide" in candidate_name
        is_holdout = command[command.index("--days") + 1 : command.index("--timestamp-max")] == ["3"]
        product_pnl = {"VEV_4000": 4.0}
        product_drawdown = {"VEV_4000": 4.0}
        total_pnl = 4.0
        if is_fail:
            total_pnl = 1000.0
            product_pnl = {"VEV_4000": -80.0, "VEV_4500": 1080.0 if is_holdout else 1000.0}
            product_drawdown = {"VEV_4000": 95.0, "VEV_4500": 5.0}
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": total_pnl,
                        "max_day_drawdown": 8.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 1, "VEV_4500": 1 if is_fail else 0},
                        "product_pnl": product_pnl,
                        "product_max_drawdown": product_drawdown,
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.2,
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)

    result = service.run_algorithm_autoresearch_experiments(
        {
            "session_id": session.session_id,
            "rounds": [4],
            "variant_labels": ["deep_caps_tight", "deep_caps_wide"],
            "max_experiments": 2,
            "max_total_runtime_seconds": 60,
            "per_experiment_timeout_seconds": 10,
        }
    )

    ranked = result["ranked_labels"]
    assert ranked.index(next(label for label in ranked if "deep_caps_tight" in label)) < ranked.index(
        next(label for label in ranked if "deep_caps_wide" in label)
    )
    assert result["best_variant"]["variant_key"] == "deep_caps_tight"
    assert result["best_variant"]["hard_gate_pass"] is True


def test_trader_data_gate_is_named_internal_configurable_threshold() -> None:
    service = service_for_tmp(make_work_dir("trader_data_internal_gate"))
    result = {
        "runs": [
            {
                "round": "ROUND_4",
                "split": "holdout",
                "final_total_pnl": 10.0,
                "max_day_drawdown": 1.0,
                "sharpe_proxy": 0.0,
                "sortino_proxy": 0.0,
                "limit_violations": 0,
                "max_trader_data_len": 120,
                "product_pnl": {"VEV_4000": 10.0},
                "product_max_drawdown": {"VEV_4000": 1.0},
                "max_abs_position": {"VEV_4000": 1},
            }
        ]
    }

    fail = service._algorithm_experiment_score_result(result, trader_data_internal_safety_threshold=120)
    passed = service._algorithm_experiment_score_result(result, trader_data_internal_safety_threshold=121)

    assert fail["trader_data_safety_threshold_kind"] == "internal_promotion_safety_threshold"
    assert fail["trader_data_official_architecture_limit_chars"] == 50000
    assert fail["trader_data_len_ok"] is False
    assert fail["hard_gate_pass"] is False
    assert passed["trader_data_len_ok"] is True
    assert passed["hard_gate_pass"] is True


def test_algorithm_product_holdout_gate_flags_single_fill_open_inventory() -> None:
    service = service_for_tmp(make_work_dir("product_holdout_open_inventory"))
    result = {
        "runs": [
            {
                "round": "ROUND_4",
                "split": "holdout",
                "final_total_pnl": 20.0,
                "max_day_drawdown": 30.0,
                "sharpe_proxy": 0.0,
                "sortino_proxy": 0.0,
                "limit_violations": 0,
                "max_trader_data_len": 20,
                "product_pnl": {"VEV_5100": -12.765, "VEV_4000": 32.765},
                "product_max_drawdown": {"VEV_5100": 84.974, "VEV_4000": 4.0},
                "max_abs_position": {"VEV_5100": 1, "VEV_4000": 1},
                "fill_qty": {"VEV_5100": 1, "VEV_4000": 8},
                "end_position": {"VEV_5100": 1, "VEV_4000": 0},
                "end_position_abs_sum": {"VEV_5100": 1, "VEV_4000": 0},
                "end_position_day_count": {"VEV_5100": 1, "VEV_4000": 0},
            }
        ]
    }

    scored = service._algorithm_experiment_score_result(result, trader_data_internal_safety_threshold=100)
    failed = scored["per_round_product_holdout"]["failed_rows"]
    v5100 = next(row for row in failed if row["product"] == "VEV_5100")

    assert scored["hard_gate_pass"] is False
    assert "open_inventory_translation_risk" in scored["score_reasons"]
    assert v5100["open_position"] is True
    assert v5100["one_sided_open_fill"] is True
    assert "open_position_negative_pnl" in v5100["failure_reasons"]
    assert "single_fill_open_inventory" in v5100["failure_reasons"]


def test_algorithm_product_holdout_gate_allows_profitable_closed_or_deep_inventory() -> None:
    service = service_for_tmp(make_work_dir("product_holdout_deep_inventory"))
    gate = service._algorithm_experiment_product_holdout_gate(
        [
            {
                "round": "ROUND_4",
                "split": "holdout",
                "product_pnl": {"VEV_4000": 120.0},
                "product_max_drawdown": {"VEV_4000": 20.0},
                "max_abs_position": {"VEV_4000": 6},
                "fill_qty": {"VEV_4000": 80},
                "end_position": {"VEV_4000": -4},
                "end_position_abs_sum": {"VEV_4000": 4},
                "end_position_day_count": {"VEV_4000": 1},
            }
        ]
    )

    assert gate["pass"] is True
    row = gate["product_metric_rows"][0]
    assert row["open_position"] is True
    assert row["one_sided_open_fill"] is False


def test_round4_replay_gate_rejects_day3_open_inventory_translation_risk() -> None:
    service = service_for_tmp(make_work_dir("round4_open_inventory_gate"))
    aggregate = {
        "final_total_pnl": 20.0,
        "max_day_drawdown": 30.0,
        "limit_violations": 0,
        "max_trader_data_len": 20,
        "product_pnl": {"VEV_5100": -12.765, "VEV_4000": 32.765},
        "product_max_drawdown": {"VEV_5100": 84.974, "VEV_4000": 4.0},
        "max_abs_position": {"VEV_5100": 1, "VEV_4000": 1},
        "fill_qty": {"VEV_5100": 1, "VEV_4000": 8},
        "end_position": {"VEV_5100": 1, "VEV_4000": 0},
        "end_position_abs_sum": {"VEV_5100": 1, "VEV_4000": 0},
        "end_position_day_count": {"VEV_5100": 1, "VEV_4000": 0},
    }

    gate = service._round4_replay_gate(
        [{"name": "q25", "aggregate": aggregate}, {"name": "day3_q25", "aggregate": aggregate}],
        {"counterparty_present": True},
        market_trade_lag=1,
        trader_data_internal_safety_threshold=100,
    )

    assert gate["pass"] is False
    assert gate["hard_safety_pass"] is False
    assert gate["checks"]["day3_open_inventory_ok"] is False
    assert gate["per_round_product_holdout"]["failed_rows"][0]["product"] == "VEV_5100"


def test_round5_replay_gate_rejects_timestamp_99900_product_holdout_failure() -> None:
    service = service_for_tmp(make_work_dir("round5_short_product_holdout"))
    aggregate = {
        "final_total_pnl": 20.0,
        "max_day_drawdown": 30.0,
        "limit_violations": 0,
        "max_trader_data_len": 20,
        "product_pnl": {"OXYGEN_SHAKE_MINT": -12.0, "PEBBLES_XL": 32.0},
        "product_max_drawdown": {"OXYGEN_SHAKE_MINT": 84.0, "PEBBLES_XL": 4.0},
        "max_abs_position": {"OXYGEN_SHAKE_MINT": 1, "PEBBLES_XL": 1},
        "fill_qty": {"OXYGEN_SHAKE_MINT": 1, "PEBBLES_XL": 8},
        "end_position": {"OXYGEN_SHAKE_MINT": 1, "PEBBLES_XL": 0},
        "end_position_abs_sum": {"OXYGEN_SHAKE_MINT": 1, "PEBBLES_XL": 0},
        "end_position_day_count": {"OXYGEN_SHAKE_MINT": 1, "PEBBLES_XL": 0},
    }

    gate = service._round5_replay_gate(
        [
            {"name": "q25", "aggregate": aggregate, "timestamp_max": 99900},
            {"name": "day4_q25", "aggregate": aggregate, "timestamp_max": 99900},
        ],
        trader_data_internal_safety_threshold=100,
    )

    assert gate["official_short_horizon"] is True
    assert gate["per_round_product_holdout"]["pass"] is False
    assert gate["checks"]["day4_product_holdout_ok"] is False
    assert gate["pass"] is False
    assert gate["hard_safety_pass"] is False
    failed = gate["per_round_product_holdout"]["failed_rows"][0]
    assert failed["product"] == "OXYGEN_SHAKE_MINT"
    assert "single_fill_open_inventory" in failed["failure_reasons"]


def test_round5_replay_gate_marks_missing_passive_proof_as_promotion_blocker() -> None:
    service = service_for_tmp(make_work_dir("round5_passive_proof_blocker"))
    aggregate = {
        "final_total_pnl": 50.0,
        "max_day_drawdown": 5.0,
        "limit_violations": 0,
        "max_trader_data_len": 20,
        "product_pnl": {"PEBBLES_XL": 50.0},
        "product_max_drawdown": {"PEBBLES_XL": 5.0},
        "max_abs_position": {"PEBBLES_XL": 2},
        "fill_qty": {"PEBBLES_XL": 20},
        "end_position": {"PEBBLES_XL": 0},
        "end_position_abs_sum": {"PEBBLES_XL": 0},
        "end_position_day_count": {"PEBBLES_XL": 0},
        "order_intent_summary": {
            "totals": {
                "orders": 2,
                "submitted_qty": 10.0,
                "replay_filled_qty": 4.0,
                "simulated_marketable_qty": 1.0,
                "simulated_passive_submitted_qty": 9.0,
                "simulated_passive_filled_qty": 3.0,
            },
            "by_product": {
                "PEBBLES_XL": {
                    "orders": 2,
                    "submitted_qty": 10.0,
                    "replay_filled_qty": 4.0,
                    "simulated_marketable_qty": 1.0,
                    "simulated_passive_submitted_qty": 9.0,
                    "simulated_passive_filled_qty": 3.0,
                    "official_denominator_proven": False,
                }
            },
            "by_likelihood": {
                "simulated_passive_qshare": {
                    "submitted_qty": 9.0,
                    "replay_filled_qty": 3.0,
                    "official_denominator_proven": False,
                }
            },
        },
    }

    gate = service._round5_replay_gate(
        [{"name": "day4_q25", "aggregate": aggregate, "timestamp_max": 999900}],
        trader_data_internal_safety_threshold=100,
    )

    assert gate["pass"] is True
    assert gate["promotion_ready"] is False
    assert "round5_official_fill_posterior_unavailable" in gate["promotion_blockers"]
    posterior = gate["official_fill_posterior"]
    assert posterior["available"] is False
    assert posterior["pass"] is False
    assert posterior["promotion_blocker"] is True
    assert posterior["order_intent_overview"]["official_denominator_available"] is False
    assert posterior["order_intent_overview"]["by_product"]["PEBBLES_XL"]["submitted_qty"] == pytest.approx(10.0)


def test_round4_record_fill_posterior_flags_replay_only_product() -> None:
    service = service_for_tmp(make_work_dir("round4_record_fill_posterior"))

    check = service._round4_record_fill_posterior_check(
        {"fill_qty": {"VEV_5100": 1.0, "VEV_4000": 2.0}},
        {
            "posterior_kind": "official_fill_posterior_v1",
            "audit_count": 1,
            "by_product": {
                "VEV_4000": {"submitted_qty": 10.0, "filled_qty": 2.0, "fill_rate": 0.2},
            },
        },
    )

    assert check["available"] is True
    assert check["pass"] is False
    failed = next(row for row in check["failed_rows"] if row["product"] == "VEV_5100")
    assert failed["official_submitted_qty"] == 0.0
    assert failed["replay_fill_qty"] == 1.0


def test_alpha_autoresearch_loop_uses_algorithm_experiment_lane_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_algorithm_lane")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round3 algorithm autoresearch",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
    )
    calls = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        calls.append(payload)
        active = service.store.load(payload["session_id"])
        best = {
            "label": "algo_exp_best",
            "variant_key": "deep_caps_tight",
            "candidate_path": str(work / "best.py"),
            "robust_score": 123.0,
            "improvement_vs_baseline": 10.0,
            "holdout_pass": True,
            "primary_final_total_pnl": 20.0,
        }
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {
            "best_variant": best,
            "artifact_path": str(work / "artifact.json"),
        }
        active.status = "paused"
        active.last_summary = "fake algorithm experiments"
        service.store.save(active)
        return {"summary": "fake algorithm experiments", "best_variant": best}

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)
    monkeypatch.setattr(
        service,
        "continue_session",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("legacy continue should not run")),
    )

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "iteration_runtime_ms": 120000,
            "run_algorithm_experiments": True,
            "auto_synthesize": False,
            "run_round3_replay_batch": False,
        }
    )

    assert calls
    assert service._algorithm_experiment_rounds(service.store.load(session.session_id), calls[0]) == [3, 4]
    assert result["best_candidate"]["kind"] == "algorithm_autoresearch_experiment"
    assert result["best_candidate"]["robust_pass"] is True


def test_alpha_continuous_agent_loop_forwards_recipes_and_returns_budget_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_continuous_agent_loop")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 continuous agent recipes",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    calls = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        calls.append(payload)
        active = service.store.load(payload["session_id"])
        best = {
            "label": "agent_recipe",
            "variant_key": "agent_recipe",
            "candidate_path": str(work / "agent.py"),
            "robust_score": 1.0,
            "improvement_vs_baseline": 0.0,
            "hard_gate_pass": False,
        }
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {
            "best_variant": best,
            "artifact_path": str(work / "agent_artifact.json"),
        }
        service.store.save(active)
        return {"summary": "agent experiment", "best_variant": best}

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        active.status = "paused"
        active.last_summary = "no replay"
        service.store.save(active)
        return {"session_id": active.session_id, "status": "paused", "summary": "no replay", "frontier_changed": False}

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)
    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "continuous_agent_autoresearch": True,
            "max_iterations": 1,
            "max_total_runtime_seconds": 120,
            "algorithm_experiment_fixed_time_budget_seconds": 5,
            "research_program": "program.md: keep proposing direct algorithm variants",
            "agent_recipes": [
                {
                    "label": "agent recipe",
                    "hypothesis": "test payload forwarding",
                    "source": Path("algorithm.py").read_text(),
                }
            ],
            "auto_synthesize": False,
            "run_round4_replay_batch": False,
        }
    )
    contract = result["continuous_agent_budget_contract"]

    assert calls
    assert calls[0]["agent_recipes"][0]["label"] == "agent recipe"
    assert calls[0]["fixed_time_budget_seconds"] == 5
    assert calls[0]["research_program"].startswith("program.md")
    assert result["next_action"] == "propose_more_agent_recipes"
    assert contract["should_continue"] is True
    assert contract["proposal_input"] == "agent_recipes"
    assert contract["validation_tool"] == "run_algorithm_autoresearch_experiments"
    assert contract["forbidden_duplicate_labels"] == ["agent recipe"]


def test_alpha_loop_stops_after_repeated_cached_algorithm_result_without_continuous_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_repeated_cache")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round3 algorithm cache",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
    )
    calls = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        calls.append(payload)
        active = service.store.load(payload["session_id"])
        best = {
            "label": "algo_cached",
            "variant_key": "deep_caps_tight",
            "robust_score": 10.0,
            "improvement_vs_baseline": 0.0,
            "hard_gate_pass": False,
        }
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {"best_variant": best}
        active.status = "paused"
        active.last_summary = "cached algorithm"
        service.store.save(active)
        return {
            "summary": "cached algorithm",
            "best_variant": best,
            "dedup_status": "hit",
            "dedup_fingerprint": "same-cache",
        }

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 5,
            "run_algorithm_experiments": True,
            "run_round3_replay_batch": False,
            "repeated_cache_stop_count": 2,
            "no_frontier_change_stop_count": 10,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert len(calls) == 2
    assert result["stopped_reason"] == "repeated_cached_algorithm_result"
    assert result["terminal_next_action"]["stopped_reason"] == "repeated_cached_algorithm_result"
    assert result["terminal_next_action"]["suggested_payload_overrides"]["run_algorithm_experiments"] is True
    assert artifact["iterations"][-1]["stop_trigger"] == "repeated_cached_algorithm_result"


def test_alpha_loop_recovers_repeated_algorithm_cache_when_continuous_budget_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_repeated_cache_continuous")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round3 continuous algorithm cache",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
    )
    algorithm_calls = []
    continue_payloads = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        algorithm_calls.append(payload)
        active = service.store.load(payload["session_id"])
        best = {
            "label": "algo_cached",
            "variant_key": "deep_caps_tight",
            "robust_score": 10.0,
            "improvement_vs_baseline": 0.0,
            "hard_gate_pass": False,
        }
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {"best_variant": best}
        active.status = "paused"
        active.last_summary = "cached algorithm"
        service.store.save(active)
        return {
            "summary": "cached algorithm",
            "best_variant": best,
            "dedup_status": "hit",
            "dedup_fingerprint": "same-cache",
        }

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        continue_payloads.append(dict(payload))
        active.status = "paused"
        active.last_summary = "no replay"
        service.store.save(active)
        return {"session_id": active.session_id, "status": "paused", "summary": "no replay", "frontier_changed": False}

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)
    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "continuous_agent_autoresearch": True,
            "max_iterations": 4,
            "max_total_runtime_seconds": 120,
            "algorithm_experiment_fixed_time_budget_seconds": 5,
            "run_algorithm_experiments": True,
            "run_round3_replay_batch": False,
            "repeated_cache_stop_count": 2,
            "no_frontier_change_stop_count": 10,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert len(algorithm_calls) == 2
    assert len(continue_payloads) == 4
    assert result["stopped_reason"] == "max_iterations"
    assert result["continuous_agent_budget_contract"]["should_continue"] is True
    assert artifact["iterations"][1]["stop_trigger"] is None
    assert artifact["iterations"][1]["algorithm_cache_recovery"]["action"] == "suppress_duplicate_algorithm_lane_and_widen_generator"
    assert artifact["iterations"][2]["algorithm_experiments_suppressed"]["reason"] == "repeated_cached_algorithm_result"
    assert continue_payloads[2]["generator_expansion"]["strategy"] == "stall_recovery_generator_expansion"


def test_alpha_loop_stops_after_no_frontier_change(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("alpha_no_frontier")
    service = service_for_tmp(work)
    session = service.store.create(objective="alpha no frontier", products=["ASH_COATED_OSMIUM"])

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        active.status = "paused"
        active.last_summary = "no change"
        service.store.save(active)
        return {"session_id": active.session_id, "status": "paused", "summary": "no change", "frontier_changed": False}

    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 5,
            "run_algorithm_experiments": False,
            "no_frontier_change_stop_count": 2,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["iteration_count"] == 2
    assert result["stopped_reason"] == "no_frontier_change"
    assert result["next_action"] == "expand_generator_recipes_or_parents"
    assert artifact["iterations"][-1]["no_frontier_change_count"] == 2
    assert artifact["terminal_next_action"]["suggested_payload_overrides"]["synthesis_max_variants"] >= 8


def test_alpha_loop_widens_generator_after_first_no_frontier_change(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("alpha_generator_expansion")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 generator expansion",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    payloads = []

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        payloads.append(dict(payload))
        active.status = "paused"
        active.last_summary = "no change"
        service.store.save(active)
        return {
            "session_id": active.session_id,
            "status": "paused",
            "summary": "no change",
            "frontier_changed": False,
        }

    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 3,
            "run_algorithm_experiments": False,
            "no_frontier_change_stop_count": 2,
            "synthesis_max_variants": 4,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "no_frontier_change"
    assert "generator_expansion" not in payloads[0]
    assert payloads[1]["generator_expansion"]["strategy"] == "stall_recovery_generator_expansion"
    assert payloads[1]["synthesis_max_variants"] == 8
    assert artifact["iterations"][1]["continue_payload"]["generator_expansion"]["stall_count"] == 1


def test_alpha_loop_generator_expansion_can_recover_before_terminal_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("alpha_generator_expansion_recovery")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 generator recovery",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    payloads = []

    def fake_continue(active, payload: dict, operation: dict) -> dict:
        payloads.append(dict(payload))
        changed = bool(payload.get("generator_expansion"))
        active.status = "paused"
        active.last_summary = "changed" if changed else "no change"
        service.store.save(active)
        return {
            "session_id": active.session_id,
            "status": "paused",
            "summary": active.last_summary,
            "frontier_changed": changed,
            "replay_label_set_changed": changed,
        }

    monkeypatch.setattr(service, "_continue_session_inline", fake_continue)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 3,
            "run_algorithm_experiments": False,
            "no_frontier_change_stop_count": 2,
            "synthesis_max_variants": 4,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "max_iterations"
    assert payloads[1]["generator_expansion"]["stall_count"] == 1
    assert artifact["iterations"][1]["frontier_changed"] is True
    assert artifact["iterations"][1]["no_frontier_change_count"] == 0


def test_round4_alpha_loop_runs_explicit_round3_gate_when_algorithm_rounds_include_3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_round4_r3_gate")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 with r3 gate",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    round3_payloads = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        active = service.store.load(payload["session_id"])
        active.status = "paused"
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {
            "best_variant": {"label": "algo", "robust_score": 1.0}
        }
        service.store.save(active)
        return {"summary": "algorithm", "best_variant": {"label": "algo", "robust_score": 1.0}}

    def fake_round3(payload: dict) -> dict:
        round3_payloads.append(payload)
        active = service.store.load(payload["session_id"])
        active.evidence_snapshots["round3_replay_batch"] = {
            "summary": "round3",
            "gate": {"pass": True},
        }
        service.store.save(active)
        return {"summary": "round3", "gate": {"pass": True}}

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)
    monkeypatch.setattr(service, "run_round3_replay_batch", fake_round3)
    monkeypatch.setattr(service, "run_round4_replay_batch", lambda payload: {"summary": "round4"})

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "algorithm_experiment_rounds": [3],
            "run_round4_replay_batch": False,
            "timestamp_max": 12345,
        }
    )

    assert round3_payloads
    assert round3_payloads[0]["timestamp_max"] == 12345
    assert round3_payloads[0]["response_mode"] == "artifact_only"
    assert result["iteration_count"] == 1


def test_alpha_round4_empty_frontier_skips_algorithm_fallback_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_round4_empty_no_fallback")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 empty frontier",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )

    def fail_replay(_payload: dict) -> dict:
        raise AssertionError("algorithm.py fallback replay should not run without candidate labels")

    monkeypatch.setattr(service, "run_round4_replay_batch", fail_replay)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "auto_synthesize": False,
            "run_algorithm_experiments": False,
            "run_round4_replay_batch": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["iteration_count"] == 1
    assert result["stopped_reason"] == "empty_generated_labels"
    assert result["terminal_next_action"]["stopped_reason"] == "empty_generated_labels"
    assert result["terminal_next_action"]["suggested_payload_overrides"]["run_algorithm_experiments"] is True
    assert "fallback disabled" in artifact["iterations"][0]["continue_response"]["summary"]
    assert artifact["iterations"][0]["empty_generated_labels"] is True


def test_alpha_continuous_zero_generation_requests_agent_recipes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_continuous_empty_generation")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 empty continuous frontier",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )

    def fail_replay(_payload: dict) -> dict:
        raise AssertionError("empty generation should not replay algorithm.py fallback")

    monkeypatch.setattr(service, "run_round4_replay_batch", fail_replay)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "continuous_agent_autoresearch": True,
            "max_iterations": 1,
            "max_total_runtime_seconds": 120,
            "algorithm_experiment_fixed_time_budget_seconds": 5,
            "auto_synthesize": False,
            "run_algorithm_experiments": False,
            "run_round4_replay_batch": True,
        }
    )

    assert result["stopped_reason"] == "agent_recipes_required_after_empty_generation"
    assert result["next_action"] == "propose_more_agent_recipes"
    assert result["terminal_next_action"]["action"] == "propose_more_agent_recipes"
    assert result["continuous_agent_budget_contract"]["should_continue"] is True


def test_alpha_legacy_zero_generation_requests_agent_recipes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_legacy_empty_generation")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round2 empty continuous frontier",
        products=["ASH_COATED_OSMIUM"],
        dataset_scope={"round": "ROUND_2"},
    )

    def empty_synthesis(active_session, _payload: dict) -> str:
        active_session.evidence_snapshots["auto_synthesis"] = {"variant_count": 0, "variants": []}
        service.store.save(active_session)
        return "Auto-synthesis ran but found no new candidate variants."

    def empty_batch(active_session, **_kwargs) -> dict:
        active_session.evidence_snapshots["candidate_generation"] = {"candidate_labels": []}
        active_session.generated_batches.append({"batch_id": "gen_001", "candidate_labels": []})
        service.store.save(active_session)
        return {"candidate_labels": []}

    monkeypatch.setattr(service, "_maybe_auto_synthesize", empty_synthesis)
    monkeypatch.setattr(service, "_generate_candidate_batch_internal", empty_batch)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "continuous_agent_autoresearch": True,
            "max_iterations": 1,
            "max_total_runtime_seconds": 120,
            "algorithm_experiment_fixed_time_budget_seconds": 5,
            "auto_synthesize": True,
            "run_algorithm_experiments": False,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "agent_recipes_required_after_empty_generation"
    assert result["next_action"] == "propose_more_agent_recipes"
    assert artifact["iterations"][0]["continue_response"]["empty_generated_labels"] is True


def test_alpha_frontier_signature_uses_semantic_identity_for_clone_labels() -> None:
    work = make_work_dir("alpha_semantic_signature")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="semantic clone identity",
        products=["VEV_5000"],
        dataset_scope={"round": "ROUND_3"},
    )

    def add_candidate(label: str, semantic: str, clone: str) -> None:
        path = work / f"{label}.py"
        path.write_text(
            "\n".join(
                [
                    f"# Candidate Label: {label}",
                    f"# Candidate Metadata: {json.dumps({'semantic_fingerprint': semantic, 'clone_cluster_id': clone})}",
                    "class Trader:",
                    "    pass",
                    "",
                ]
            )
        )
        service.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=label,
            kind="candidate",
            product_family="round3",
            source="test",
        )

    add_candidate("vev_clone_a", "same-semantic", "same-cluster")
    add_candidate("vev_clone_b", "same-semantic", "same-cluster")
    add_candidate("vev_clone_c", "other-semantic", "other-cluster")

    session.generated_batches.append({"batch_id": "auto_synth_001", "candidate_labels": ["vev_clone_a"]})
    signature_a = service._alpha_autoresearch_frontier_signature(
        service._alpha_autoresearch_frontier_state(session)
    )
    session.generated_batches[-1] = {"batch_id": "auto_synth_002", "candidate_labels": ["vev_clone_b"]}
    signature_b = service._alpha_autoresearch_frontier_signature(
        service._alpha_autoresearch_frontier_state(session)
    )
    session.generated_batches[-1] = {"batch_id": "auto_synth_003", "candidate_labels": ["vev_clone_c"]}
    signature_c = service._alpha_autoresearch_frontier_signature(
        service._alpha_autoresearch_frontier_state(session)
    )

    assert signature_b == signature_a
    assert signature_c != signature_a


def test_alpha_semantic_progress_requires_new_identity_or_family() -> None:
    service = service_for_tmp(make_work_dir("alpha_semantic_progress"))
    before = {
        "latest_generated_semantic_fingerprints": ["same"],
        "latest_generated_clone_cluster_ids": ["cluster"],
        "latest_generated_product_families": ["round4"],
        "latest_generated_families": ["round4"],
        "latest_generated_recipes": ["recipe"],
    }
    clone_after = {
        **before,
        "latest_generated_labels": ["new_label_same_clone"],
    }
    new_family_after = {
        **before,
        "latest_generated_product_families": ["round4", "hydrogel"],
    }

    assert service._alpha_semantic_progress_changed(before, clone_after) is False
    assert service._alpha_semantic_progress_changed(before, new_family_after) is True


def test_continuous_contract_reports_forbidden_semantic_coverage() -> None:
    service = service_for_tmp(make_work_dir("alpha_contract_semantic"))
    contract = service._continuous_agent_budget_contract(
        {
            "continuous_agent_autoresearch": True,
            "algorithm_experiment_timeout_seconds": 1,
            "agent_recipes": [{"label": "old", "source": "class Trader:\n    pass\n"}],
        },
        {"round": "ROUND_4"},
        deadline=time.monotonic() + 10,
        iterations=[
            {
                "iteration": 1,
                "semantic_progress_changed": False,
                "semantic_coverage_after": {
                    "semantic_fingerprints": ["fp"],
                    "clone_cluster_ids": ["cluster"],
                    "product_families": ["round4"],
                },
            }
        ],
        stopped_reason="no_frontier_change",
    )

    assert contract["should_continue"] is True
    assert contract["forbidden_semantic_fingerprints"] == ["fp"]
    assert contract["forbidden_clone_cluster_ids"] == ["cluster"]
    assert contract["required_product_family_coverage"]["already_seen"] == ["round4"]
    assert contract["artifact_summary_for_next_recipe"]["last_semantic_progress_changed"] is False


def test_generate_official_rerun_bundle_empty_registry_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("official_bundle_empty_registry")
    service = service_for_tmp(work)
    session = service.store.create(objective="official empty", products=["VEV_4000"])
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="unregistered",
            label="unregistered_wait",
            name="unregistered wait",
            hypothesis="missing registry candidate",
            candidate_path=str(work / "missing.py"),
            kind="candidate",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=1.0,
            diversification_score=None,
            confidence=0.5,
            main_risks=[],
            evidence_summary="needs official",
            metadata={"promotion": {"decision": "wait_official"}},
        )
    ]
    service.store.save(session)

    monkeypatch.setattr(
        service,
        "_numeric_baseline_ids",
        lambda _session: (_ for _ in ()).throw(AssertionError("baseline scan should not run")),
    )
    monkeypatch.setattr(
        service,
        "_official_candidate_identity",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("candidate hash should not run")),
    )

    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 5})

    assert bundle["candidate_count"] == 0
    assert bundle["fast_empty"] is True
    assert bundle["empty_reason"] == "no_wait_official_registry_candidates"
    assert bundle["skipped_unregistered_wait_official_labels"] == ["unregistered_wait"]


def test_generate_official_rerun_bundle_excludes_upload_unsafe_candidate() -> None:
    work = make_work_dir("official_bundle_upload_preflight")
    service = service_for_tmp(work)
    base_path = work / "base_candidate.py"
    base_path.write_text("class Trader:\n    def run(self, state):\n        return {}, 0, ''\n")
    unsafe_path = work / "unsafe_wrapper.py"
    unsafe_path.write_text(
        "\n".join(
            [
                "import importlib.util",
                "from pathlib import Path",
                f"_p = Path({str(base_path.resolve())!r})",
                "_s = importlib.util.spec_from_file_location('_base', str(_p))",
                "_b = importlib.util.module_from_spec(_s)",
                "_s.loader.exec_module(_b)",
                "Trader = _b.Trader",
                "",
            ]
        )
    )
    label = "upload_unsafe_wait"
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=str(unsafe_path),
        thesis="unsafe wrapper",
        kind="algorithm_autoresearch_experiment",
        product_family="round5",
        source="algorithm_autoresearch",
    )
    session = service.store.create(
        objective="official upload preflight",
        products=["ROBOT_DISHES"],
        dataset_scope={"round": "ROUND_5"},
    )
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="unsafe",
            label=label,
            name=label,
            hypothesis="unsafe wrapper",
            candidate_path=str(unsafe_path),
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="not_run",
            estimated_edge=1.0,
            diversification_score=None,
            confidence=0.7,
            main_risks=[],
            evidence_summary="needs official",
            metadata={"promotion": {"decision": "wait_official"}},
        )
    ]
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle(
        {"session_id": session.session_id, "candidate_labels": [label], "limit": 1}
    )

    assert bundle["candidate_count"] == 0
    assert bundle["skipped_official_upload_unsafe_labels"] == [label]
    block = bundle["skipped_official_upload_unsafe_candidates"][0]
    assert block["block_reason"] == "official_upload_preflight_failed"
    codes = {
        failure["code"]
        for failure in block["official_upload_safety_failures"]
        if failure["stage"] == "official_upload_safety"
    }
    assert {"dynamic_file_import", "local_absolute_path_literal"}.issubset(codes)


def test_official_bundle_prefers_final_vev5100_shortlist_over_stale_frontier_order() -> None:
    work = make_work_dir("official_bundle_vev5100_shortlist")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="vev5100 shortlist",
        products=["VEV_5100"],
        dataset_scope={"round": "ROUND_4"},
    )

    def add_candidate(label: str, robust: float, orders: int) -> None:
        path = work / f"{label}.py"
        path.write_text("class Trader:\n    def run(self, state):\n        return {}, 0, ''\n")
        service.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=label,
            kind="algorithm_autoresearch_experiment",
            product_family="round4",
            source="algorithm_autoresearch",
        )
        session.candidate_frontier.append(
            CandidateRecord(
                candidate_id=f"id_{len(session.candidate_frontier)}",
                label=label,
                name=label,
                hypothesis=label,
                candidate_path=str(path),
                kind="algorithm_autoresearch_experiment",
                suite_verdict="eligible_for_official_batch",
                restore_verdict="not_run",
                estimated_edge=robust,
                diversification_score=None,
                confidence=0.7,
                main_risks=[],
                evidence_summary="wait official",
                metadata={
                    "promotion": {"decision": "wait_official", "reasons": ["algorithm_autoresearch_keep"]},
                    "algorithm_metrics": {
                        "robust_score": robust,
                        "improvement_vs_baseline": 10.0,
                        "holdout_final_total_pnl": 180.0,
                        "tie_breaker": {
                            "submitted_order_count": orders,
                            "max_product_drawdown": 48.0,
                            "official_fill_likelihood": 44.0,
                        },
                    },
                },
            )
        )

    add_candidate("algo_exp_69c8d6ab82_v5100_spread4_no_late68_cap1_b4", 999.0, 20)
    add_candidate("algo_exp_69c8d6ab82_v5100_spread4_no_late70_cap1_b4", 382.8, 260)
    add_candidate("algo_exp_69c8d6ab82_v5100_spread4_chain30_no_late73_cap1_b4", 382.8, 277)
    add_candidate("algo_exp_c5c1db382d_v5100_entry_after50_registered_cap1_b7", 382.8, 219)
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 3})

    assert [item["candidate_label"] for item in bundle["candidates"]] == [
        "algo_exp_c5c1db382d_v5100_entry_after50_registered_cap1_b7",
        "algo_exp_69c8d6ab82_v5100_spread4_chain30_no_late73_cap1_b4",
        "algo_exp_69c8d6ab82_v5100_spread4_no_late70_cap1_b4",
    ]
    assert bundle["candidates"][0]["final_shortlist_rank"] == 1
    assert bundle["ranking_kind"] == "official_rerun_bundle_dual_rank_v2"
    assert bundle["ranking_views"]["robust_score"][0]["candidate_label"] == (
        "algo_exp_69c8d6ab82_v5100_spread4_no_late68_cap1_b4"
    )
    assert bundle["candidates"][0]["robust_score_rank"] is not None
    assert bundle["candidates"][0]["low_order_replay_rank"] is not None


def test_official_bundle_separates_robust_and_low_order_ranking_views() -> None:
    work = make_work_dir("official_bundle_dual_rank")
    service = service_for_tmp(work)
    session = service.store.create(objective="dual rank", products=["ROBOT_DISHES"], dataset_scope={"round": "ROUND_5"})

    def add_candidate(label: str, robust: float, orders: int) -> None:
        path = work / f"{label}.py"
        path.write_text("class Trader:\n    def run(self, state):\n        return {}, 0, ''\n")
        service.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=label,
            kind="algorithm_autoresearch_experiment",
            product_family="round5",
            source="test",
        )
        session.candidate_frontier.append(
            CandidateRecord(
                candidate_id=f"id_{label}",
                label=label,
                name=label,
                hypothesis=label,
                candidate_path=str(path),
                kind="algorithm_autoresearch_experiment",
                suite_verdict="eligible_for_official_batch",
                restore_verdict="not_run",
                estimated_edge=robust,
                diversification_score=None,
                confidence=0.7,
                main_risks=[],
                evidence_summary="wait",
                metadata={
                    "promotion": {"decision": "wait_official"},
                    "algorithm_metrics": {
                        "robust_score": robust,
                        "improvement_vs_baseline": robust,
                        "holdout_final_total_pnl": robust,
                        "tie_breaker": {
                            "submitted_order_count": orders,
                            "max_product_drawdown": 10.0,
                            "official_fill_likelihood": 1.0,
                        },
                    },
                },
            )
        )

    add_candidate("robust_high_many_orders", 100.0, 500)
    add_candidate("robust_lower_few_orders", 50.0, 5)
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 2})

    assert bundle["ranking_views"]["robust_score"][0]["candidate_label"] == "robust_high_many_orders"
    assert bundle["ranking_views"]["low_order_replay"][0]["candidate_label"] == "robust_lower_few_orders"
    by_label = {item["candidate_label"]: item for item in bundle["candidates"]}
    assert by_label["robust_high_many_orders"]["robust_score_rank"] == 1
    assert by_label["robust_lower_few_orders"]["low_order_replay_rank"] == 1
    assert by_label["robust_high_many_orders"]["bundle_rank"] == 1
    assert by_label["robust_high_many_orders"]["frontier_rank"] == by_label["robust_high_many_orders"]["rank"]
    assert by_label["robust_high_many_orders"]["rank_components"]["submitted_order_count"] == 500.0


def test_official_bundle_filters_explicit_requested_labels() -> None:
    work = make_work_dir("official_bundle_explicit_labels")
    service = service_for_tmp(work)
    session = service.store.create(objective="explicit bundle", products=["VEV_4000"], dataset_scope={"round": "ROUND_5"})

    def add_candidate(label: str, robust: float) -> None:
        path = work / f"{label}.py"
        path.write_text("class Trader:\n    def run(self, state):\n        return {}, 0, ''\n")
        service.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=label,
            kind="algorithm_autoresearch_experiment",
            product_family="round5",
            source="test",
        )
        session.candidate_frontier.append(
            CandidateRecord(
                candidate_id=f"id_{label}",
                label=label,
                name=label,
                hypothesis=label,
                candidate_path=str(path),
                kind="algorithm_autoresearch_experiment",
                suite_verdict="eligible_for_official_batch",
                restore_verdict="not_run",
                estimated_edge=robust,
                diversification_score=None,
                confidence=0.7,
                main_risks=[],
                evidence_summary="wait",
                metadata={
                    "promotion": {"decision": "wait_official"},
                    "algorithm_metrics": {"robust_score": robust, "improvement_vs_baseline": robust},
                },
            )
        )

    add_candidate("not_requested", 1000.0)
    add_candidate("requested_low", 1.0)
    add_candidate("requested_high", 2.0)
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle(
        {
            "session_id": session.session_id,
            "limit": 5,
            "candidate_labels": ["requested_low", "requested_high"],
        }
    )

    assert [item["candidate_label"] for item in bundle["candidates"]] == ["requested_high", "requested_low"]
    assert bundle["requested_candidate_labels"] == ["requested_low", "requested_high"]
    assert "not_requested" not in [item["candidate_label"] for item in bundle["candidates"]]


def test_official_bundle_prefers_latest_replay_shortlist_over_stale_frontier_order() -> None:
    work = make_work_dir("official_bundle_replay_shortlist")
    service = service_for_tmp(work)
    session = service.store.create(objective="replay shortlist", products=["VEV_4000"], dataset_scope={"round": "ROUND_5"})

    def add_candidate(label: str, robust: float) -> None:
        path = work / f"{label}.py"
        path.write_text("class Trader:\n    def run(self, state):\n        return {}, 0, ''\n")
        service.candidate_registry[label] = CandidateSpec(
            label=label,
            path=str(path),
            thesis=label,
            kind="algorithm_autoresearch_experiment",
            product_family="round5",
            source="test",
        )
        session.candidate_frontier.append(
            CandidateRecord(
                candidate_id=f"id_{label}",
                label=label,
                name=label,
                hypothesis=label,
                candidate_path=str(path),
                kind="algorithm_autoresearch_experiment",
                suite_verdict="eligible_for_official_batch",
                restore_verdict="not_run",
                estimated_edge=robust,
                diversification_score=None,
                confidence=0.7,
                main_risks=[],
                evidence_summary="wait",
                metadata={
                    "promotion": {"decision": "wait_official"},
                    "algorithm_metrics": {"robust_score": robust, "improvement_vs_baseline": robust},
                },
            )
        )

    add_candidate("stale_frontier_top", 1000.0)
    add_candidate("replay_winner", 1.0)
    sweep_path = work / "round5_sweep.json"
    sweep = {
        "status": "completed",
        "candidate_reports": [
            {
                "candidate_label": "stale_frontier_top",
                "gate": {"pass": True, "hard_safety_pass": True, "risk_adjusted": {"q25": {"final_total_pnl": 5.0}}},
            },
            {
                "candidate_label": "replay_winner",
                "gate": {"pass": True, "hard_safety_pass": True, "risk_adjusted": {"q25": {"final_total_pnl": 50.0}}},
            },
        ],
    }
    sweep_path.write_text(json.dumps(sweep))
    session.evidence_snapshots["round5_replay_candidates"] = {
        "artifact_path": str(sweep_path),
        "status": "completed",
        "candidate_labels": ["stale_frontier_top", "replay_winner"],
        "candidate_count": 2,
        "completed_candidate_labels": ["stale_frontier_top", "replay_winner"],
        "completed_candidate_count": 2,
        "candidate_metric_summaries": [
            {"candidate_label": "stale_frontier_top", "pass": True, "hard_safety_pass": True},
            {"candidate_label": "replay_winner", "pass": True, "hard_safety_pass": True},
        ],
        "pass_count": 2,
        "generated_at": "2026-04-28T00:00:00+00:00",
        "updated_at": "2026-04-28T00:00:01+00:00",
    }
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 2})

    assert [item["candidate_label"] for item in bundle["candidates"]] == ["replay_winner", "stale_frontier_top"]
    assert bundle["candidates"][0]["latest_replay_shortlist_rank"] == 1


def test_replay_gate_demotes_top_candidates_and_official_bundle() -> None:
    work = make_work_dir("replay_gate_demotes_frontier")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="demote failed replay",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    candidate_path = str(Path("algorithm.py").resolve())
    service.candidate_registry = {
        label: CandidateSpec(
            label=label,
            path=candidate_path,
            thesis=label,
            kind="algorithm_autoresearch_experiment",
            product_family="round4",
            source="test",
        )
        for label in ("failed_wait", "passed_wait")
    }
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="failed-id",
            label="failed_wait",
            name="failed",
            hypothesis="failed later replay",
            candidate_path=candidate_path,
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=99.0,
            diversification_score=None,
            confidence=0.9,
            main_risks=[],
            evidence_summary="stale wait",
            metadata={"promotion": {"decision": "wait_official", "checks": {"hard_gate_pass": True}}},
        ),
        CandidateRecord(
            candidate_id="passed-id",
            label="passed_wait",
            name="passed",
            hypothesis="passed replay",
            candidate_path=candidate_path,
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=10.0,
            diversification_score=None,
            confidence=0.5,
            main_risks=[],
            evidence_summary="fresh wait",
            metadata={"promotion": {"decision": "wait_official", "checks": {"hard_gate_pass": True}}},
        ),
    ]
    session.evidence_snapshots["round4_replay_candidates"] = {
        "status": "completed",
        "batch_id": "sweep",
        "artifact_path": str(work / "sweep.json"),
        "candidate_labels": ["failed_wait", "passed_wait"],
        "candidate_count": 2,
        "completed_candidate_labels": ["failed_wait", "passed_wait"],
        "completed_candidate_count": 2,
        "pass_count": 1,
        "candidate_metric_summaries": [
            {"candidate_label": "failed_wait", "pass": False, "hard_safety_pass": False},
            {"candidate_label": "passed_wait", "pass": True, "hard_safety_pass": True},
        ],
        "generated_at": "2026-04-28T00:00:00+00:00",
        "updated_at": "2026-04-28T00:00:01+00:00",
    }
    service.store.save(session)

    top = service.get_top_candidates({"session_id": session.session_id, "limit": 5})
    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 5})
    reloaded = service.store.load(session.session_id)

    assert [candidate["label"] for candidate in top["candidates"]] == ["passed_wait"]
    assert top["replay_gate_excluded_labels"] == ["failed_wait"]
    assert bundle["candidate_count"] == 1
    assert bundle["candidates"][0]["candidate_label"] == "passed_wait"
    assert bundle["skipped_replay_gate_rejected_labels"] == ["failed_wait"]
    failed = next(candidate for candidate in reloaded.candidate_frontier if candidate.label == "failed_wait")
    assert failed.metadata["promotion"]["decision"] == "reject"
    assert failed.metadata["replay_gate_disqualification"]["label"] == "failed_wait"


def test_official_bundle_allows_requested_baseline_equivalent_round5_short_gate_reject() -> None:
    work = make_work_dir("round5_baseline_equivalent_bundle")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round5 baseline equivalent",
        products=["ROBOT_DISHES"],
        dataset_scope={"round": "ROUND_5"},
    )
    label = "algo_exp_round5_baseline_equiv"
    candidate_path = work / f"{label}.py"
    candidate_path.write_text(Path("algorithm.py").read_text())
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=str(candidate_path),
        thesis="baseline equivalent official-short failure",
        kind="algorithm_autoresearch_experiment",
        product_family="round5",
        source="test",
    )
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="round5-baseline-equiv-id",
            label=label,
            name=label,
            hypothesis="candidate improves while sharing baseline short-gate failure",
            candidate_path=str(candidate_path),
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=2.0,
            diversification_score=None,
            confidence=0.7,
            main_risks=[],
            evidence_summary="short gate reject only",
            metadata={
                "promotion": {
                    "decision": "reject",
                    "reasons": ["algorithm_autoresearch_keep", "latest_replay_gate_failed"],
                    "checks": {"hard_gate_pass": False},
                },
                "algorithm_metrics": {"robust_score": 2.0, "improvement_vs_baseline": 2.0},
            },
        )
    ]
    failure_signature = [
        {
            "product": "UV_VISOR_MAGENTA",
            "failure_reasons": ["single_fill_open_inventory"],
            "product_pnl": 648.0,
            "product_max_drawdown": 0.0,
            "fill_qty": 10,
            "end_position": 10,
            "end_position_abs_sum": 10,
        }
    ]
    session.evidence_snapshots["round5_replay_candidates"] = {
        "status": "completed",
        "artifact_path": str(work / "candidate_sweep.json"),
        "candidate_labels": [label],
        "candidate_count": 1,
        "completed_candidate_labels": [label],
        "completed_candidate_count": 1,
        "pass_count": 0,
        "candidate_metric_summaries": [
            {
                "candidate_label": label,
                "pass": False,
                "hard_safety_pass": False,
                "official_short_horizon": True,
                "product_holdout_pass": False,
                "product_holdout_failure_signature": failure_signature,
                "q25": {"final_total_pnl": 101.0, "max_day_drawdown": 9.0},
            }
        ],
        "generated_at": "2026-04-28T00:00:00+00:00",
        "updated_at": "2026-04-28T00:00:01+00:00",
    }
    session.evidence_snapshots["round5_replay_batch"] = {
        "candidate_label": "anchor_reference",
        "candidate_path": str(Path("algorithm.py").resolve()),
        "gate": {
            "pass": False,
            "hard_safety_pass": False,
            "official_short_horizon": True,
            "risk_adjusted": {"q25": {"final_total_pnl": 100.0, "max_day_drawdown": 10.0}},
            "per_round_product_holdout": {
                "pass": False,
                "failed_rows": failure_signature,
            },
        },
        "generated_at": "2026-04-28T00:00:02+00:00",
    }
    service.store.save(session)

    bundle = service.generate_official_rerun_bundle(
        {"session_id": session.session_id, "candidate_labels": [label], "limit": 1}
    )

    assert bundle["candidate_count"] == 1
    assert bundle["candidates"][0]["candidate_label"] == label
    waiver = bundle["candidates"][0]["baseline_equivalent_replay_gate_waiver"]
    assert waiver["waiver_kind"] == "baseline_equivalent_official_short_product_holdout"
    assert waiver["candidate_q25"]["final_total_pnl"] == 101.0
    assert bundle["skipped_replay_gate_rejected_labels"] == []


def test_request_patch_plan_accepts_label_for_wait_official_gated_diff() -> None:
    work = make_work_dir("patch_plan_wait_label")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="patch plan label",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    candidate_path = work / "candidate.py"
    candidate_path.write_text(Path("algorithm.py").read_text().replace("DEEP_TAKER_PROBE_TOTAL_LIMIT = 4", "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0", 1))
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="wait-id",
            label="wait_label",
            name="wait",
            hypothesis="needs official",
            candidate_path=str(candidate_path),
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=1.0,
            diversification_score=None,
            confidence=0.5,
            main_risks=[],
            evidence_summary="wait",
            metadata={"promotion": {"decision": "wait_official", "checks": {"hard_gate_pass": True}}},
        )
    ]
    service.store.save(session)

    plan = service.request_patch_plan({"session_id": session.session_id, "candidate_label": "wait_label"})

    assert plan["candidate_id"] == "wait-id"
    assert plan["candidate_label"] == "wait_label"
    assert plan["patch_plan_kind"] == "gated_wait_official_diff"
    assert plan["official_gate_required"] is True
    assert plan["blocked_from_live_patch"] is True
    assert plan["promotion_bypass"] is False
    assert plan["implementation_diff"]["available"] is True
    assert "DEEP_TAKER_PROBE_TOTAL_LIMIT = 0" in plan["implementation_diff"]["unified_diff"]


def test_alpha_round4_empty_synthesis_does_not_replay_stale_previous_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_round4_stale_labels")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 stale labels",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    active = service.store.load(session.session_id)
    active.generated_batches.append(
        {
            "batch_id": "old_batch",
            "candidate_labels": ["round4_old"],
            "eligible_candidate_labels": ["round4_old"],
        }
    )
    service.store.save(active)
    service.candidate_registry = {
        "round4_old": CandidateSpec(
            label="round4_old",
            path=str(Path("algorithm.py").resolve()),
            thesis="old",
            kind="round4",
            product_family="round4",
            source="test",
        )
    }

    def no_new_synthesis(active_session, _payload: dict) -> str:
        service.store.save(active_session)
        return "no fresh variants"

    def fail_replay(_payload: dict) -> dict:
        raise AssertionError("stale generated labels should not replay after empty fresh synthesis")

    monkeypatch.setattr(service, "_maybe_auto_synthesize", no_new_synthesis)
    monkeypatch.setattr(service, "run_round4_replay_batch", fail_replay)

    result = service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 2,
            "run_algorithm_experiments": False,
            "run_round4_replay_batch": True,
            "auto_synthesize": True,
        }
    )
    artifact = json.loads(Path(result["artifact_path"]).read_text())

    assert result["stopped_reason"] == "empty_generated_labels"
    assert artifact["iterations"][0]["empty_generated_labels"] is True
    assert artifact["iterations"][0]["continue_response"]["generated_label_count"] == 0


def test_alpha_loop_forces_proxy_off_for_promotion_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("alpha_proxy_off")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 proxy off",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    algorithm_payloads = []
    replay_payloads = []

    def fake_algorithm_experiments(payload: dict) -> dict:
        algorithm_payloads.append(payload)
        active = service.store.load(payload["session_id"])
        active.status = "paused"
        active.evidence_snapshots["algorithm_autoresearch_experiments"] = {
            "best_variant": {"label": "algo", "robust_score": 1.0}
        }
        service.store.save(active)
        return {"summary": "algorithm", "best_variant": {"label": "algo", "robust_score": 1.0}}

    def fake_round4(payload: dict) -> dict:
        replay_payloads.append(payload)
        return {"summary": "round4"}

    monkeypatch.setattr(service, "run_algorithm_autoresearch_experiments", fake_algorithm_experiments)
    monkeypatch.setattr(service, "run_round3_replay_batch", lambda payload: {"summary": "round3"})
    monkeypatch.setattr(service, "run_round4_replay_batch", fake_round4)

    service.run_alpha_autoresearch_loop(
        {
            "session_id": session.session_id,
            "max_iterations": 1,
            "algorithm_experiment_rounds": [4],
            "deep_pair_proxy_fills": True,
            "run_round4_replay_batch": True,
        }
    )

    assert algorithm_payloads[0]["deep_pair_proxy_fills"] is False
    assert algorithm_payloads[0]["requested_deep_pair_proxy_fills"] is True
    assert replay_payloads[0]["deep_pair_proxy_fills"] is False
    assert replay_payloads[0]["response_mode"] == "artifact_only"


def test_discovery_days_feed_idea_and_holdout_days_feed_round_aware() -> None:
    work = make_work_dir("scope_days")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="scope",
        products=["ASH_COATED_OSMIUM"],
        dataset_scope={
            "round": "ROUND_2",
            "discovery_days": ["day_discovery"],
            "holdout_days": ["day_holdout"],
        },
    )

    idea = service._build_idea_library_command(session, work / "idea.json", ["candidate"])
    round_aware = service._build_round_aware_command(session, work / "round.json", ["candidate"])

    assert "day_discovery" in idea
    assert "day_holdout" not in idea
    assert "day_holdout" in round_aware
    assert "day_discovery" not in round_aware
    assert "--rounds" not in round_aware


def test_round3_synthesis_emits_round3_candidate_metadata() -> None:
    work = make_work_dir("round3_synth")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round3",
        products=["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT", "VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
        session_role="generator",
    )

    result = service.synthesize_candidate_variants(
        {
            "session_id": session.session_id,
            "max_variants": 3,
        }
    )

    assert result["variant_count"] == 3
    assert result["round"] == "ROUND_3"
    assert result["legacy_pepper_osmium_synthesis_disabled"] is True
    assert result["parent_labels"] == ["anchor_reference"]
    for variant in result["variants"]:
        path = Path(variant["path"])
        source = path.read_text()
        metadata = candidate_metadata_for_path(path)
        assert metadata["family"] == "round3"
        assert str(metadata["recipe"]).startswith("round3_")
        assert "model_pepper_root" not in source
        assert "model_osmium" not in source
        assert "INTARIAN_PEPPER_ROOT" not in source
        assert "ASH_COATED_OSMIUM" not in source


def test_round4_synthesis_retags_reused_round3_surface() -> None:
    work = make_work_dir("round4_synth")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 counterparty generator",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )

    result = service.synthesize_candidate_variants(
        {
            "session_id": session.session_id,
            "max_variants": 1,
        }
    )
    variant = result["variants"][0]
    metadata = candidate_metadata_for_path(Path(variant["path"]))
    reloaded = load_candidate_registry()

    assert result["round"] == "ROUND_4"
    assert variant["label"].startswith("round4_")
    assert not variant["label"].startswith("round3_")
    assert Path(variant["path"]).stem.startswith("round4_")
    assert variant["family"] == "round4"
    assert metadata["family"] == "round4"
    assert metadata["components"]["round"] == "ROUND_4"
    assert metadata["components"]["source_product_surface"] == "ROUND_3"
    assert Path(variant["path"]).read_text().splitlines()[0].startswith("# Candidate Label: round4_")
    assert reloaded[variant["label"]].product_family == "round4"


def test_round4_retag_recomputes_round4_semantic_identity() -> None:
    work = make_work_dir("round4_synth_identity")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 semantic identity",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )

    result = service.synthesize_candidate_variants({"session_id": session.session_id, "max_variants": 1})
    variant = result["variants"][0]
    round4_metadata = candidate_metadata_for_path(Path(variant["path"]))
    source_round3_label = round4_metadata["components"]["source_round3_label"]
    round3_metadata = candidate_metadata_for_path(generated_candidate_path_for_label(source_round3_label))

    assert round4_metadata["family"] == "round4"
    assert str(round4_metadata["recipe"]).startswith("round4_")
    assert round4_metadata["semantic_fingerprint"] != round3_metadata["semantic_fingerprint"]
    assert round4_metadata["clone_cluster_id"] != round3_metadata["clone_cluster_id"]


def test_round5_synthesis_uses_current_algorithm_templates_not_legacy_pepper_osmium() -> None:
    work = make_work_dir("round5_synth")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round5 generator",
        products=["ROBOT_DISHES"],
        dataset_scope={"round": "ROUND_5"},
        session_role="generator",
    )

    result = service.synthesize_candidate_variants({"session_id": session.session_id, "max_variants": 3})

    assert result["round"] == "ROUND_5"
    assert result["legacy_pepper_osmium_synthesis_disabled"] is True
    assert result["first_class_round5_synthesis"] is True
    assert result["variant_count"] == 3
    assert result["parent_labels"] == ["anchor_reference"]
    for variant in result["variants"]:
        path = Path(variant["path"])
        source = path.read_text()
        metadata = candidate_metadata_for_path(path)
        assert metadata["family"] == "round5"
        assert metadata["product_family"] == "round5"
        assert str(metadata["recipe"]).startswith("round5_")
        assert "INTARIAN_PEPPER_ROOT" not in source
        assert "ASH_COATED_OSMIUM" not in source
        assert "ROUND5_PRODUCTS" in source


def test_round5_generate_around_resolves_session_frontier_algorithm_label_with_stale_registry() -> None:
    work = make_work_dir("round5_generate_around_stale_registry")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round5 stale registry",
        products=["ROBOT_DISHES"],
        dataset_scope={"round": "ROUND_5"},
        session_role="generator",
    )
    label = "algo_exp_stale_round5_anchor"
    candidate_path = work / f"{label}.py"
    metadata = {
        "family": "round5",
        "product_family": "round5",
        "kind": "algorithm_autoresearch_experiment",
        "source": "algorithm_autoresearch",
        "recipe": "agent_algorithm_autoresearch",
    }
    candidate_path.write_text(
        candidate_label_header(label)
        + candidate_metadata_header(metadata)
        + Path("algorithm.py").read_text()
    )
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="round5-anchor-id",
            label=label,
            name=label,
            hypothesis="detached registered candidate",
            candidate_path=str(candidate_path),
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=1.0,
            diversification_score=None,
            confidence=0.7,
            main_risks=[],
            evidence_summary="wait",
            metadata={"promotion": {"decision": "wait_official"}},
        )
    ]
    service.candidate_registry = {}
    service.store.save(session)

    result = service.generate_around_candidate(
        {"session_id": session.session_id, "candidate_label": label, "max_variants": 1}
    )

    assert result["round"] == "ROUND_5"
    assert result["anchor_label"] == label
    assert result["parent_labels"] == [label]
    assert result["variant_count"] == 1
    assert result["variants"][0]["parent_labels"] == [label]


def test_round4_synthesis_expands_to_new_recipe_pool_across_batches() -> None:
    work = make_work_dir("round4_synth_expansion")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 novelty expansion",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )

    first = service.synthesize_candidate_variants({"session_id": session.session_id, "max_variants": 6})
    second = service.synthesize_candidate_variants({"session_id": session.session_id, "max_variants": 12})
    first_labels = {variant["label"] for variant in first["variants"]}
    second_labels = {variant["label"] for variant in second["variants"]}
    first_metadata = [candidate_metadata_for_path(Path(variant["path"])) for variant in first["variants"]]
    second_metadata = [candidate_metadata_for_path(Path(variant["path"])) for variant in second["variants"]]
    second_recipes = {metadata["recipe"] for metadata in second_metadata}

    assert first["variant_count"] == 6
    assert second["variant_count"] == 12
    assert first_labels.isdisjoint(second_labels)
    assert "round4_deep_reservation_soft" in second_recipes
    assert "round4_deep_taker_probe_strict" in second_recipes
    assert "round4_iv_flow_only" in second_recipes
    assert {metadata["semantic_fingerprint"] for metadata in first_metadata}.isdisjoint(
        {metadata["semantic_fingerprint"] for metadata in second_metadata}
    )
    reloaded = service.store.load(session.session_id)
    assert reloaded.evidence_snapshots["synthesized_candidates"]["excluded_prior_label_count"] >= 6


def test_round4_generate_around_uses_round4_template_branch() -> None:
    work = make_work_dir("round4_generate_around")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 generate around",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )

    result = service.generate_around_candidate({"session_id": session.session_id, "max_variants": 2})
    reloaded = service.store.load(session.session_id)

    assert result["round"] == "ROUND_4"
    assert result["variant_count"] == 2
    assert all(variant["label"].startswith("round4_") for variant in result["variants"])
    assert reloaded.generated_batches[-1]["batch_id"].startswith("round4_around_")


def test_round4_generate_around_preserves_algorithm_experiment_anchor() -> None:
    work = make_work_dir("round4_generate_around_algo_anchor")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 algorithm anchor",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )
    label = "algo_exp_test_anchor"
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=str(Path("algorithm.py").resolve()),
        thesis="algorithm experiment anchor",
        kind="algorithm_autoresearch_experiment",
        product_family="round4",
        source="test",
    )

    result = service.generate_around_candidate(
        {"session_id": session.session_id, "candidate_label": label, "max_variants": 1}
    )

    assert result["round"] == "ROUND_4"
    assert result["parent_labels"][0] == label
    assert result["anchor_label"] == label
    assert "anchor_reference" not in result["parent_labels"]
    assert result["variants"][0]["label"].endswith(f"__{label}")
    assert result["variants"][0]["parent_labels"] == [label]


def test_round4_ablate_preserves_algorithm_experiment_anchor_and_budget_guard() -> None:
    work = make_work_dir("round4_ablate_algo_anchor")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round4 algorithm ablation anchor",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
        session_role="generator",
    )
    label = "algo_exp_test_ablate_anchor"
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=str(Path("algorithm.py").resolve()),
        thesis="algorithm experiment anchor",
        kind="algorithm_autoresearch_experiment",
        product_family="round4",
        source="test",
    )

    result = service.ablate_candidate(
        {"session_id": session.session_id, "candidate_label": label, "max_variants": 1, "timeout_seconds": 30}
    )

    assert result["round"] == "ROUND_4"
    assert result["anchor_label"] == label
    assert result["variants"][0]["label"].endswith(f"__{label}")
    assert result["variants"][0]["parent_labels"] == [label]
    assert result["wall_clock_guard"]["enabled"] is True
    assert result["wall_clock_guard"]["budget_seconds"] == 30
    assert result["wall_clock_guard"]["completed_variant_count"] == 1


def test_official_bundle_defaults_to_session_round_logs_root() -> None:
    work = make_work_dir("official_bundle_round4_root")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round4 bundle root",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    label = "round4_wait_for_official"
    candidate_path = str(Path("algorithm.py").resolve())
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=candidate_path,
        thesis="wait official",
        kind="algorithm_autoresearch_experiment",
        product_family="round4",
        source="test",
    )
    session.candidate_frontier = [
        CandidateRecord(
            candidate_id="round4_wait",
            label=label,
            name="round4 wait",
            hypothesis="needs official",
            candidate_path=candidate_path,
            kind="algorithm_autoresearch_experiment",
            suite_verdict="eligible_for_official_batch",
            restore_verdict="self_check_pass",
            estimated_edge=1.0,
            diversification_score=None,
            confidence=0.5,
            main_risks=[],
            evidence_summary="needs official",
            metadata={"promotion": {"decision": "wait_official"}},
        )
    ]
    service.store.save(session)

    top = service.get_top_candidates({"session_id": session.session_id, "limit": 1})
    bundle = service.generate_official_rerun_bundle({"session_id": session.session_id, "limit": 1})

    assert "ROUND_4_TEST" in top["official_rerun_bundle_preview"]["logs_root"]
    assert "ROUND_4_TEST" in top["official_rerun_bundle_preview"]["candidates"][0][
        "record_official_batch_payload_template"
    ]["logs_root"]
    assert "ROUND_4_TEST" in bundle["logs_root"]


def test_round4_replay_reuses_completed_matching_fingerprint_before_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = make_work_dir("round4_replay_reuse")
    service = service_for_tmp(work)
    label = "round4_cached_replay"
    service.candidate_registry[label] = CandidateSpec(
        label=label,
        path=str(Path("algorithm.py").resolve()),
        thesis="cached replay",
        kind="algorithm_autoresearch_experiment",
        product_family="round4",
        source="test",
    )
    session = service.store.create(
        objective="round4 replay reuse",
        products=["VEV_4000"],
        dataset_scope={"round": "ROUND_4"},
    )
    payload = {
        "session_id": session.session_id,
        "candidate_labels": [label],
        "response_mode": "compact",
        "queue_shares": [0.25],
        "include_taker": True,
        "include_day3_q25": True,
        "timestamp_max": 99900,
        "market_trade_lag": 1,
    }
    fingerprint = service._replay_sweep_fingerprint("round4", [label], {**payload, "deep_pair_proxy_fills": False})
    artifact_path = service.store.artifact_dir(session.session_id) / "round4_replay_candidate_sweep_cached.json"
    cached_report = {
        "batch_kind": "round4_replay_candidate_sweep",
        "batch_id": "cached",
        "status": "completed",
        "candidate_labels": [label],
        "candidate_count": 1,
        "completed_candidate_count": 1,
        "completed_candidate_labels": [label],
        "candidate_reports": [],
        "pass_count": 1,
        "response_mode": "compact",
        "replay_fingerprint": fingerprint,
        "summary": "cached round4 replay",
        "generated_at": "2026-04-27T00:00:00+00:00",
    }
    artifact_path.write_text(json.dumps(cached_report, indent=2, sort_keys=True))
    session.evidence_snapshots["round4_replay_candidates"] = {
        "artifact_path": str(artifact_path),
        "status": "completed",
        "replay_fingerprint": fingerprint,
    }
    service.store.save(session)

    def fail_run_command(*_args, **_kwargs):
        raise AssertionError("completed replay artifact should be reused before retry")

    monkeypatch.setattr(service, "_run_command", fail_run_command)

    result = service.run_round4_replay_batch(payload)

    assert result["reused_completed_replay_artifact"] is True
    assert result["cache_metadata"]["status"] == "hit"
    assert result["artifact_path"] == str(artifact_path)


def test_round3_continue_session_auto_synthesis_skips_legacy_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("round3_continue")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round3 generator",
        products=["HYDROGEL_PACK", "VELVETFRUIT_EXTRACT", "VEV_4000"],
        dataset_scope={"round": "ROUND_3"},
        session_role="generator",
    )

    def fail_legacy(*_args, **_kwargs):
        raise AssertionError("legacy Round 1/2 eval path used for Round 3")

    monkeypatch.setattr(service, "_run_idea_library_refresh", fail_legacy)
    monkeypatch.setattr(service, "_run_round_aware_batch", fail_legacy)
    monkeypatch.setattr(service, "_build_idea_library_command", fail_legacy)
    monkeypatch.setattr(service, "_build_round_aware_command", fail_legacy)

    result = service.continue_session(
        {
            "session_id": session.session_id,
            "auto_synthesize": True,
            "synthesis_max_variants": 2,
            "run_round_aware": True,
        }
    )

    assert result["status"] == "paused"
    assert result["round3_context"]["latest_run_id"]
    assert result["synthesized_candidates"]["variant_count"] == 2
    assert result["candidate_selection_plan"]["budget_plan"]["legacy_idea_library_enabled"] is False
    assert result["candidate_selection_plan"]["budget_plan"]["legacy_round_aware_enabled"] is False
    assert result["eval_cache_preflight"]["checks"] == []


def test_round3_preflight_disables_legacy_eval_checks() -> None:
    work = make_work_dir("round3_preflight")
    service = service_for_tmp(work)
    service.candidate_registry = load_candidate_registry()
    session = service.store.create(
        objective="round3 preflight",
        products=["HYDROGEL_PACK"],
        dataset_scope={"round": "ROUND_3"},
        session_role="generator",
    )
    service.synthesize_candidate_variants({"session_id": session.session_id, "max_variants": 1})

    result = service.preflight_eval_cache(
        {
            "session_id": session.session_id,
            "include_latest_generated": True,
            "run_round_aware": True,
            "run_idea_library": True,
        }
    )

    assert result["round3_replay_only"] is True
    assert result["checks"] == []
    assert result["would_skip_all_requested_subprocesses"] is False


def test_generated_batch_preflight_blocks_failed_latest_labels_even_include_all() -> None:
    work = make_work_dir("candidate_preflight_batch")
    service = service_for_tmp(work)
    good_path = work / "good_candidate.py"
    bad_path = work / "bad_candidate.py"
    good_path.write_text("from algorithm import Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    pass\n")
    bad_path.write_text("from algorithm import NO_SUCH_SYMBOL\n\nclass Trader:\n    pass\n")
    service.candidate_registry = {
        "good_candidate": CandidateSpec(
            label="good_candidate",
            path=str(good_path),
            thesis="good",
            kind="round3_template",
            product_family="round3",
            source="test",
        ),
        "bad_candidate": CandidateSpec(
            label="bad_candidate",
            path=str(bad_path),
            thesis="bad",
            kind="round3_template",
            product_family="round3",
            source="test",
        ),
    }
    session = service.store.create(
        objective="round3 preflight",
        products=["HYDROGEL_PACK"],
        dataset_scope={"round": "ROUND_3"},
    )
    session.generated_batches.append(
        {
            "batch_id": "round3_synth_001",
            "candidate_labels": ["good_candidate", "bad_candidate"],
            "proposals": [{"label": "good_candidate"}, {"label": "bad_candidate"}],
        }
    )

    summary = service._apply_candidate_preflight_to_generated_batch(
        session,
        0,
        source_context="test_generated_batch",
    )

    assert summary["pass_count"] == 1
    assert summary["fail_count"] == 1
    assert session.generated_batches[0]["candidate_labels"] == ["good_candidate", "bad_candidate"]
    assert session.generated_batches[0]["eligible_candidate_labels"] == ["good_candidate"]
    assert session.generated_batches[0]["preflight_blocked_candidate_labels"] == ["bad_candidate"]
    assert service._latest_synthesized_batch_labels(session, include_all=True) == ["good_candidate"]


def test_candidate_batch_generation_excludes_preflight_failures() -> None:
    work = make_work_dir("candidate_preflight_generation")
    service = service_for_tmp(work)
    good_path = work / "good_candidate.py"
    bad_path = work / "bad_candidate.py"
    good_path.write_text("from algorithm import Trader as BaseTrader\n\nclass Trader(BaseTrader):\n    pass\n")
    bad_path.write_text("from algorithm import NO_SUCH_SYMBOL\n\nclass Trader:\n    pass\n")
    service.candidate_registry = {
        "good_candidate": CandidateSpec(
            label="good_candidate",
            path=str(good_path),
            thesis="good",
            kind="round3_template",
            product_family="round3",
            source="test",
        ),
        "bad_candidate": CandidateSpec(
            label="bad_candidate",
            path=str(bad_path),
            thesis="bad",
            kind="round3_template",
            product_family="round3",
            source="test",
        ),
    }
    session = service.store.create(
        objective="round3 generation",
        products=["HYDROGEL_PACK"],
        dataset_scope={"round": "ROUND_3"},
        max_candidates_per_batch=3,
    )

    batch = service._generate_candidate_batch_internal(
        session,
        batch_size=3,
        include_rejected=False,
        focus_family="round3",
        exclude_labels=set(),
        include_historical_controls=True,
        persist=False,
    )

    assert batch["candidate_labels"] == ["good_candidate"]
    assert batch["candidate_preflight"]["pass_count"] == 1
    assert batch["candidate_preflight"]["fail_count"] == 1
    assert batch["preflight_blocked_candidate_labels"] == ["bad_candidate"]


def test_round3_replay_batch_rejects_failed_candidate_before_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    work = make_work_dir("candidate_preflight_replay")
    service = service_for_tmp(work)
    session = service.store.create(
        objective="round3 replay",
        products=["HYDROGEL_PACK"],
        dataset_scope={"round": "ROUND_3"},
    )
    bad_path = work / "bad_candidate.py"
    bad_path.write_text("from algorithm import NO_SUCH_SYMBOL\n\nclass Trader:\n    pass\n")
    monkeypatch.setattr(
        service,
        "_run_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("subprocess should not run")),
    )

    with pytest.raises(ValueError, match="failed preflight"):
        service.run_round3_replay_batch(
            {
                "session_id": session.session_id,
                "candidate_path": str(bad_path),
                "queue_shares": [0.25],
                "include_taker": False,
                "include_day2_q25": False,
            }
        )


def test_round3_replay_gate_uses_calibrated_fill_not_raw_q25_q50(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round3_calibrated_gate"))
    monkeypatch.setattr(
        service,
        "_round3_official_fill_priors",
        lambda: {
            "artifact_count": 1,
            "by_product": {},
            "by_relation": {},
            "by_product_relation": {
                "VEV_4000": {
                    "inside_bid": {"submitted_qty": 1000.0, "filled_qty": 20.0, "fill_rate": 0.02}
                }
            },
        },
    )
    runs = [
        {
            "name": "q10",
            "aggregate": {
                "final_total_pnl": 0.0,
                "max_day_drawdown": 0.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {},
            },
        },
        {
            "name": "q25",
            "aggregate": {
                "final_total_pnl": 20.0,
                "max_day_drawdown": 10.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {"VEV_4000": 10},
                "fill_qty": {"VEV_4000": 10.0},
                "product_pnl": {"VEV_4000": 20.0},
                "order_intent_summary": {
                    "by_product_relation": {
                        "VEV_4000": {"inside_bid": {"orders": 10, "submitted_qty": 100.0}}
                    }
                },
            },
        },
        {
            "name": "q50",
            "aggregate": {
                "final_total_pnl": -123.0,
                "max_day_drawdown": 20.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {"VEV_4000": 10},
                "fill_qty": {"VEV_4000": 20.0},
                "product_pnl": {"VEV_4000": -123.0},
            },
        },
    ]

    gate = service._round3_replay_gate(runs)

    assert gate["hard_safety_pass"] is True
    assert gate["calibrated_pass"] is True
    assert gate["pass"] is True
    assert "q25_profit_ok" not in gate["checks"]
    assert "q50_profit_ok" not in gate["checks"]
    assert gate["calibrated_fill_posterior"]["expected_filled_qty"] == pytest.approx(2.0)
    assert gate["qshare_upside_scenarios"]["q25"]["note"] == "scenario_only_not_promotion_gate"
    assert gate["qshare_upside_scenarios"]["q50"]["final_total_pnl"] == pytest.approx(-123.0)


def test_replay_batch_requires_explicit_labels_or_candidate_path() -> None:
    service = service_for_tmp(make_work_dir("replay_no_implicit_algorithm"))

    with pytest.raises(ValueError, match="implicit algorithm.py fallback disabled"):
        service.run_round3_replay_batch({})

    with pytest.raises(ValueError, match="implicit algorithm.py fallback disabled"):
        service.run_round4_replay_batch({})


def test_round3_replay_batch_uses_official_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round3_horizon"))
    session = service.start_or_resume_session(
        {
            "objective": "round3 horizon smoke",
            "products": ["VEV_5200"],
            "dataset_scope": {"round": "ROUND_3"},
        }
    )
    commands = []

    def fake_run_command(command, timeout_seconds):
        commands.append(command)
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {},
                        "order_intent_summary": {},
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)
    monkeypatch.setattr(service, "_round3_replay_gate", lambda runs, **_: {"pass": True, "checks": {}})

    report = service.run_round3_replay_batch(
        {
            "session_id": session["session_id"],
            "candidate_path": "algorithm.py",
            "queue_shares": [0.25],
            "include_taker": False,
            "include_day2_q25": False,
        }
    )

    assert commands
    for command in commands:
        assert command[command.index("--timestamp-max") + 1] == "99900"
    assert report["runs"][0]["timestamp_max"] == 99900


def test_round4_replay_batch_uses_lagged_counterparty_horizon(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round4_replay_batch"))
    session = service.start_or_resume_session(
        {
            "objective": "round4 replay smoke",
            "products": ["VEV_4000"],
            "dataset_scope": {"round": "ROUND_4"},
        }
    )
    commands = []

    def fake_run_command(command, timeout_seconds):
        commands.append(command)
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": 5.0,
                        "max_day_drawdown": 10.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 2},
                        "product_pnl": {"VEV_4000": 5.0},
                        "product_max_drawdown": {"VEV_4000": 10.0},
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.2,
                        "order_intent_summary": {},
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)
    monkeypatch.setattr(
        service,
        "_round4_counterparty_context",
        lambda: {
            "counterparty_present": True,
            "participant_count": 2,
            "top_participants": [],
            "top_pairs": [],
            "policy": service._round4_counterparty_policy(),
        },
    )

    report = service.run_round4_replay_batch(
        {
            "session_id": session["session_id"],
            "candidate_path": "algorithm.py",
            "timeout_seconds": 1,
        }
    )

    assert len(commands) == 5
    assert any(command[command.index("--days") + 1 : command.index("--timestamp-max")] == ["3"] for command in commands)
    for command in commands:
        assert command[1].endswith("round4_replay.py")
        assert command[command.index("--timestamp-max") + 1] == "99900"
        assert command[command.index("--market-trade-lag") + 1] == "1"
    assert report["gate"]["checks"]["counterparty_tags_present"] is True
    assert report["gate"]["checks"]["market_trades_lagged"] is True
    assert report["runs"][0]["timestamp_max"] == 99900
    assert report["runs"][0]["market_trade_lag"] == 1
    assert report["gate"]["proxy_scenario_only"] is False
    assert report["gate"]["promotion_scoring_deep_pair_proxy_fills"] is False
    assert not any("--deep-pair-proxy-fills" in command for command in commands)
    assert service.store.load(session["session_id"]).evidence_snapshots["round4_replay_batch"]["artifact_path"]


def test_round4_replay_batch_sweeps_all_candidate_labels_compactly(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round4_replay_label_sweep"))
    session = service.start_or_resume_session(
        {
            "objective": "round4 replay sweep",
            "products": ["VEV_4000"],
            "dataset_scope": {"round": "ROUND_4"},
        }
    )
    service.candidate_registry = {
        "round4_a": CandidateSpec(
            label="round4_a",
            path=str(Path("algorithm.py").resolve()),
            thesis="A",
            kind="round4",
            product_family="round4",
            source="test",
        ),
        "round4_b": CandidateSpec(
            label="round4_b",
            path=str(Path("algorithm.py").resolve()),
            thesis="B",
            kind="round4",
            product_family="round4",
            source="test",
        ),
    }
    commands = []
    progress_calls = []
    progress_snapshots = []
    active = service.store.load(session["session_id"])
    active.generated_batches.append(
        {
            "batch_id": "test_round4_generated",
            "candidate_labels": ["round4_a", "round4_b"],
            "proposals": [{"label": "round4_a"}, {"label": "round4_b"}],
        }
    )
    service.store.save(active)

    def fake_run_command(command, timeout_seconds):
        commands.append(command)
        output_path = Path(command[command.index("--output") + 1])
        days = command[command.index("--days") + 1 : command.index("--timestamp-max")]
        queue_share = command[command.index("--queue-share") + 1] if "--queue-share" in command else None
        config_name = "taker"
        if queue_share == "0.25" and days == ["3"]:
            config_name = "day3_q25"
        elif queue_share == "0.25":
            config_name = "q25"
        elif queue_share == "0.5":
            config_name = "q50"
        elif queue_share == "0.0":
            config_name = "q0"
        final_pnl = {"q25": 25.0, "day3_q25": 13.0}.get(config_name, 5.0)
        drawdown = {"q25": 7.0, "day3_q25": 3.0}.get(config_name, 10.0)
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": final_pnl,
                        "max_day_drawdown": drawdown,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 1},
                        "product_pnl": {"VEV_4000": final_pnl},
                        "product_max_drawdown": {"VEV_4000": drawdown},
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.2,
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)
    original_checkpoint_active = service._checkpoint_active_operation

    def capture_checkpoint_active(session_id, **kwargs):
        progress_calls.append(kwargs)
        return original_checkpoint_active(session_id, **kwargs)

    monkeypatch.setattr(service, "_checkpoint_active_operation", capture_checkpoint_active)
    original_persist_progress = service._persist_replay_sweep_progress

    def capture_persist_progress(**kwargs):
        original_persist_progress(**kwargs)
        snapshot = service.store.load(kwargs["session_id"]).evidence_snapshots["round4_replay_candidates"]
        progress_snapshots.append(dict(snapshot))

    monkeypatch.setattr(service, "_persist_replay_sweep_progress", capture_persist_progress)
    monkeypatch.setattr(
        service,
        "_round4_counterparty_context",
        lambda: {
            "counterparty_present": True,
            "participant_count": 2,
            "top_participants": [],
            "top_pairs": [],
            "policy": service._round4_counterparty_policy(),
        },
    )

    report = service.run_round4_replay_batch(
        {
            "session_id": session["session_id"],
            "candidate_labels": ["round4_a", "round4_b"],
            "response_mode": "artifact_only",
            "timeout_seconds": 1,
        }
    )
    reloaded = service.store.load(session["session_id"])

    assert len(commands) == 10
    assert report["candidate_labels"] == ["round4_a", "round4_b"]
    assert report["candidate_count"] == 2
    assert report["pass_count"] == 2
    assert "candidate_reports" not in report
    assert len(report["candidate_metric_summaries"]) == 2
    for metric_row in report["candidate_metric_summaries"]:
        assert metric_row["candidate_label"] in {"round4_a", "round4_b"}
        assert metric_row["q25"]["final_total_pnl"] == 25.0
        assert metric_row["q25"]["max_day_drawdown"] == 7.0
        assert metric_row["day3_q25"]["final_total_pnl"] == 13.0
        assert metric_row["day3_q25"]["days"] == [3]
        assert "runs" not in metric_row
        assert "gate" not in metric_row
    assert reloaded.evidence_snapshots["round4_replay_candidates"]["candidate_count"] == 2
    assert reloaded.evidence_snapshots["round4_replay_candidates"]["completed_candidate_count"] == 2
    assert len(reloaded.evidence_snapshots["round4_replay_candidates"]["candidate_metric_summaries"]) == 2
    assert reloaded.evidence_snapshots["round4_replay_candidates"]["response_mode"] == "artifact_only"
    assert reloaded.evidence_snapshots["round4_replay_candidates"]["artifact_type"] == "round4_replay_candidate_sweep"
    assert reloaded.evidence_snapshots["round4_replay_batch"]["candidate_label"] in {"round4_a", "round4_b"}
    assert any(
        snapshot.get("candidate_count") == 2
        and snapshot.get("completed_candidate_count") == 1
        and snapshot.get("status") == "running"
        for snapshot in progress_snapshots
    )
    assert any(
        call.get("phase") == "round4_replay"
        and call.get("progress", {}).get("candidate_count") == 2
        for call in progress_calls
    )
    assert any(
        call.get("phase") == "round4_replay_run"
        and call.get("progress", {}).get("config_count") == 5
        for call in progress_calls
    )
    compact = service.get_compact_session_status({"session_id": session["session_id"]})
    full = service.get_session_status({"session_id": session["session_id"]})
    assert compact["counts"]["evaluated_unique_replay_labels"] == 2
    assert compact["counts"]["replay_sweeps"] == 1
    assert compact["replay"]["evaluated_unique_replay_labels"] == ["round4_a", "round4_b"]
    assert compact["replay"]["latest_candidate_count"] == 2
    assert compact["replay"]["latest_completed_candidate_count"] == 2
    assert compact["replay"]["latest_pass_count"] == 2
    assert compact["replay"]["latest_response_mode"] == "artifact_only"
    assert compact["replay"]["full_sweep_json_scan"] is False
    assert compact["claim_ready"] is False
    assert compact["replay_claim_ready"] is True
    assert full["evaluated_replay_count"] == 2
    assert full["claim_ready"] is False
    assert full["replay_claim_ready"] is True
    assert full["fresh_counts"]["evaluated_unique_replay_label_count"] == 2
    assert full["fresh_counts"]["replay"]["latest_candidate_count"] == 2


def test_round4_proxy_enabled_replay_is_scenario_not_promotion_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = service_for_tmp(make_work_dir("round4_proxy_scenario"))
    session = service.start_or_resume_session(
        {
            "objective": "round4 proxy scenario",
            "products": ["VEV_4000"],
            "dataset_scope": {"round": "ROUND_4"},
        }
    )

    def fake_run_command(command, timeout_seconds):
        output_path = Path(command[command.index("--output") + 1])
        output_path.write_text(
            json.dumps(
                {
                    "aggregate": {
                        "final_total_pnl": 5.0,
                        "max_day_drawdown": 10.0,
                        "limit_violations": 0,
                        "max_trader_data_len": 10,
                        "max_abs_position": {"VEV_4000": 1},
                        "product_pnl": {"VEV_4000": 5.0},
                        "product_max_drawdown": {"VEV_4000": 10.0},
                        "sharpe_proxy": 0.1,
                        "sortino_proxy": 0.2,
                    }
                }
            )
        )

    monkeypatch.setattr(service, "_run_command", fake_run_command)
    monkeypatch.setattr(
        service,
        "_round4_counterparty_context",
        lambda: {
            "counterparty_present": True,
            "participant_count": 2,
            "top_participants": [],
            "top_pairs": [],
            "policy": service._round4_counterparty_policy(),
        },
    )

    report = service.run_round4_replay_batch(
        {
            "session_id": session["session_id"],
            "candidate_path": "algorithm.py",
            "deep_pair_proxy_fills": True,
            "timeout_seconds": 1,
        }
    )

    assert report["gate"]["proxy_scenario_only"] is True
    assert report["gate"]["promotion_scoring_deep_pair_proxy_fills"] is False
    assert report["gate"]["checks"]["deep_pair_proxy_off_for_promotion"] is False
    assert report["gate"]["pass"] is False


def test_mcp_resource_exposes_round4_counterparty_context() -> None:
    server = StdioJsonRpcServer()

    resources = server._list_resources()
    protocol = json.loads(server._read_resource("prosperityResearch://alpha_autoresearch_protocol")["text"])
    context = json.loads(server._read_resource("prosperityResearch://round4/counterparty_context")["text"])

    assert any(item["uri"] == "prosperityResearch://round4/counterparty_context" for item in resources)
    assert protocol["default_oos_splits"]["ROUND_4"]["gate"] == "round4_counterparty_replay_batch"
    assert protocol["bounded_experiment_tool"] == "run_algorithm_autoresearch_experiments"
    assert protocol["direct_algorithm_variation"]["agent_recipes"].startswith("supply label")
    assert protocol["direct_algorithm_variation"]["fixed_time_budget_seconds"].startswith("sets fixed")
    assert protocol["continuous_agent_budget_loop"]["required"] is True
    assert protocol["continuous_agent_budget_loop"]["owner"] == "outer_llm_agent"
    assert any("artifact_path" in step for step in protocol["continuous_agent_budget_loop"]["loop"])
    assert context["context_kind"] == "round4_counterparty_context"
    assert context["counterparty_present"] is True
    assert context["participant_count"] > 0


def test_prosperity_research_session_skill_scaffold_exists() -> None:
    skill_path = Path(".agents") / "skills" / "prosperity-research-session" / "SKILL.md"
    assert skill_path.exists()
    text = skill_path.read_text()
    assert "name: prosperity-research-session" in text
    for anchor in [
        "prosperityResearch",
        "start_or_resume_session",
        "get_session_status",
        "get_top_candidates",
        "continue_session",
        "run_alpha_autoresearch_loop",
        "request_patch_plan",
        "scripts/prosperity_research_cli.py",
        "subagents",
        "Guardrails",
        "deadline",
        "agent_recipes",
        "fixed_time_budget_seconds",
        "run_algorithm_autoresearch_experiments",
        "repeat until remaining budget",
        "artifact",
    ]:
        assert anchor in text


def test_mcp_jsonrpc_tools_resource_and_start_session_smoke() -> None:
    work = make_work_dir("mcp_jsonrpc_smoke")
    server = StdioJsonRpcServer()
    server.service = service_for_tmp(work)

    initialize = server._handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    tools = server._handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    protocol = server._handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": {"uri": "prosperityResearch://alpha_autoresearch_protocol"},
        }
    )
    start = server._handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "start_or_resume_session",
                "arguments": {"objective": "mcp smoke", "products": ["VEV_4000"], "dataset_scope": {"round": "ROUND_4"}},
            },
        }
    )
    start_payload = json.loads(start["result"]["content"][0]["text"])
    status = server._handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "get_session_status", "arguments": {"session_id": start_payload["session_id"]}},
        }
    )
    status_payload = json.loads(status["result"]["content"][0]["text"])

    tool_names = {tool["name"] for tool in tools["result"]["tools"]}
    protocol_payload = json.loads(protocol["result"]["contents"][0]["text"])
    assert initialize["result"]["serverInfo"]["name"] == "prosperityResearch"
    assert "run_alpha_autoresearch_loop" in tool_names
    assert "get_compact_session_status" in tool_names
    assert "cancel_session_operation" in tool_names
    assert protocol_payload["primary_tool"] == "run_alpha_autoresearch_loop"
    assert start["result"]["isError"] is False
    assert server.service.store.session_path(start_payload["session_id"]).exists()
    assert status_payload["session_id"] == start_payload["session_id"]


def test_round3_replay_gate_allows_confirmed_micro_products(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round3_micro_gate"))
    monkeypatch.setattr(
        service,
        "_round3_official_fill_priors",
        lambda: {
            "artifact_count": 1,
            "by_product": {},
            "by_relation": {},
            "by_product_relation": {
                "VEV_5200": {
                    "cross_or_marketable_sell": {"submitted_qty": 2.0, "filled_qty": 2.0, "fill_rate": 1.0}
                },
                "VEV_5300": {
                    "cross_or_marketable_sell": {"submitted_qty": 2.0, "filled_qty": 2.0, "fill_rate": 1.0}
                },
            },
        },
    )
    runs = [
        {
            "name": "q10",
            "aggregate": {
                "final_total_pnl": 0.0,
                "max_day_drawdown": 0.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {},
            },
        },
        {
            "name": "q25",
            "aggregate": {
                "final_total_pnl": 9.0,
                "max_day_drawdown": 4.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {"VEV_5200": 1, "VEV_5300": 1, "VEV_5400": 1},
                "fill_qty": {"VEV_5200": 2.0, "VEV_5300": 2.0, "VEV_5400": 0.0},
                "product_pnl": {"VEV_5200": 5.0, "VEV_5300": 4.0, "VEV_5400": 0.0},
                "order_intent_summary": {
                    "by_product_relation": {
                        "VEV_5200": {"cross_or_marketable_sell": {"orders": 1, "submitted_qty": 1.0}},
                        "VEV_5300": {"cross_or_marketable_sell": {"orders": 1, "submitted_qty": 1.0}},
                    }
                },
            },
        },
    ]

    gate = service._round3_replay_gate(runs)

    assert gate["hard_safety_pass"] is True
    assert gate["checks"]["hard_safety_disabled_products_flat"] is True
    assert gate["pass"] is True


def test_round3_replay_gate_blocks_zero_prior_tail_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    service = service_for_tmp(make_work_dir("round3_tail_gate"))
    monkeypatch.setattr(
        service,
        "_round3_official_fill_priors",
        lambda: {"artifact_count": 1, "by_product": {}, "by_relation": {}, "by_product_relation": {}},
    )
    runs = [
        {
            "name": "q10",
            "aggregate": {
                "final_total_pnl": 0.0,
                "max_day_drawdown": 0.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {},
            },
        },
        {
            "name": "q25",
            "aggregate": {
                "final_total_pnl": 500.0,
                "max_day_drawdown": 20.0,
                "limit_violations": 0,
                "max_trader_data_len": 10,
                "max_abs_position": {"VEV_6000": 50},
                "fill_qty": {"VEV_6000": 50.0},
                "product_pnl": {"VEV_6000": 500.0},
                "order_intent_summary": {
                    "by_product_relation": {
                        "VEV_6000": {"at_best_bid": {"orders": 200, "submitted_qty": 200.0}}
                    }
                },
            },
        },
    ]

    gate = service._round3_replay_gate(runs)
    posterior = gate["calibrated_fill_posterior"]

    assert gate["hard_safety_pass"] is True
    assert gate["calibrated_pass"] is False
    assert gate["pass"] is False
    assert gate["checks"]["calibrated_official_expected_fill_nonzero"] is False
    assert gate["checks"]["calibrated_unsupported_tail_not_required"] is False
    assert "VEV_6000" in posterior["unsupported_tail"]
    assert "tail replay fills have zero official fill prior" in posterior["probe_reasons"][0]
    assert gate["qshare_upside_scenarios"]["q25"]["note"] == "scenario_only_not_promotion_gate"


def test_round3_compact_replay_run_keeps_intent_overview_only() -> None:
    service = service_for_tmp(make_work_dir("round3_compact"))
    run = {
        "name": "q25",
        "order_intent_summary": {"top_level": "large"},
        "aggregate": {
            "final_total_pnl": 1.0,
            "order_intent_summary": {
                "calibration_source": "round5_replay_simulation",
                "official_denominator_available": False,
                "proven_denominators": {"available": False},
                "passive_proof_blocker": {"promotion_blocker": True},
                "totals": {"submitted_qty": 30.0},
                "by_product": {"VEV_4000": {"orders": 3, "submitted_qty": 30.0}},
                "by_likelihood": {"official_observed_passive": {"orders": 3, "submitted_qty": 30.0}},
                "by_product_relation": {"VEV_4000": {"inside_bid": {"orders": 3, "submitted_qty": 30.0}}},
            },
        },
    }

    compact = service._round3_compact_replay_run(run)
    overview = compact["aggregate"]["order_intent_overview"]

    assert "order_intent_summary" not in compact
    assert "order_intent_summary" not in compact["aggregate"]
    assert overview["by_product"]["VEV_4000"]["submitted_qty"] == pytest.approx(30.0)
    assert overview["by_likelihood"]["official_observed_passive"]["orders"] == 3
    assert overview["official_denominator_available"] is False
    assert overview["proven_denominators"]["available"] is False
    assert overview["passive_proof_blocker"]["promotion_blocker"] is True
    assert overview["totals"]["submitted_qty"] == pytest.approx(30.0)
    assert "by_product_relation" not in overview


def test_round5_replay_aggregate_emits_compact_unproven_order_intent_summary() -> None:
    from scripts import round5_replay

    aggregate = round5_replay.aggregate(
        [
            {
                "final_total_pnl": 0.0,
                "max_drawdown": 0.0,
                "product_pnl": {},
                "product_max_drawdown": {},
                "max_abs_position": {},
                "end_positions": {},
                "trader_data_len": 0,
                "max_trader_data_len": 0,
                "stats": {
                    "PEBBLES_XL_order_count": 2,
                    "PEBBLES_XL_submitted_qty": 5.0,
                    "PEBBLES_XL_taker_qty": 2.0,
                    "PEBBLES_XL_passive_rest_qty": 3.0,
                    "PEBBLES_XL_passive_fill_qty": 1.0,
                    "PEBBLES_XL_fill_count": 2,
                    "PEBBLES_XL_fill_qty": 3.0,
                },
            }
        ]
    )
    summary = aggregate["order_intent_summary"]

    assert summary["official_denominator_available"] is False
    assert summary["proven_denominators"]["available"] is False
    assert summary["passive_proof_blocker"]["promotion_blocker"] is True
    assert summary["by_product"]["PEBBLES_XL"]["submitted_qty"] == pytest.approx(5.0)
    assert summary["by_likelihood"]["submitted_total"]["replay_filled_qty"] == pytest.approx(3.0)
    assert summary["by_likelihood"]["simulated_passive_qshare"]["replay_fill_ratio"] == pytest.approx(1.0 / 3.0)
