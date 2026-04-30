from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHOR_BATCH = ROOT / "tasks" / "generated" / "official_batch_anchor.json"
DEFAULT_LOCAL_CALIBRATION_REPORT = ROOT / "tasks" / "generated" / "local_official_calibration_report.json"
DEFAULT_OFFICIAL_PROMOTION_CALIBRATION = ROOT / "tasks" / "generated" / "official_promotion_calibration.json"
REQUIRED_PROMOTION_FLOOR_KEYS = (
    "median_profit_min",
    "q1_like_profit_min",
    "min_profit_min",
    "median_max_drawdown_delta_max",
    "median_profit_delta_min",
    "q1_like_profit_delta_min",
)
ROUND4_PROMOTION_FLOORS = {
    "median_profit_min": 0.0,
    "q1_like_profit_min": 0.0,
    "min_profit_min": 0.0,
    "median_max_drawdown_delta_max": 0.0,
    "median_profit_delta_min": 0.0,
    "q1_like_profit_delta_min": 0.0,
}
ROUND5_PROMOTION_FLOORS = {
    "median_profit_min": 0.0,
    "q1_like_profit_min": 0.0,
    "min_profit_min": 0.0,
    "median_max_drawdown_delta_max": 0.0,
    "median_profit_delta_min": 0.0,
    "q1_like_profit_delta_min": 0.0,
}


def build_official_promotion_calibration(
    anchor_batch_path: Path = DEFAULT_ANCHOR_BATCH,
    local_calibration_report_path: Path = DEFAULT_LOCAL_CALIBRATION_REPORT,
) -> Dict[str, Any]:
    anchor_artifact = json.loads(anchor_batch_path.read_text()) if anchor_batch_path.exists() else {}
    local_report = json.loads(local_calibration_report_path.read_text()) if local_calibration_report_path.exists() else {}

    anchor_summary = (
        local_report.get("anchor_official_summary")
        or anchor_artifact.get("summary")
        or {}
    )
    promotion_floors = {
        "median_profit_min": float(anchor_summary.get("median_profit", 0.0)),
        "q1_like_profit_min": float(anchor_summary.get("q1_like_profit", 0.0)),
        "min_profit_min": float(anchor_summary.get("min_profit", 0.0)),
        "median_max_drawdown_delta_max": 0.0,
        "median_profit_delta_min": 0.0,
        "q1_like_profit_delta_min": 0.0,
    }
    return {
        "schema_version": 2,
        "calibration_kind": "round_scoped_official_batch",
        "sources": {
            "anchor_batch_path": str(anchor_batch_path),
            "local_calibration_report_path": str(local_calibration_report_path),
        },
        "anchor_summary": anchor_summary,
        "promotion_floors": promotion_floors,
        "round_promotion_floors": {
            "ROUND_2": {
                "promotion_floors": promotion_floors,
                "require_baseline_delta": False,
                "require_official_fill_posterior": False,
            },
            "ROUND_4": {
                "promotion_floors": ROUND4_PROMOTION_FLOORS,
                "require_baseline_delta": True,
                "require_official_fill_posterior": True,
            },
            "ROUND_5": {
                "promotion_floors": ROUND5_PROMOTION_FLOORS,
                "require_baseline_delta": True,
                "require_official_fill_posterior": False,
            },
        },
    }


def load_official_promotion_calibration(
    path: Path = DEFAULT_OFFICIAL_PROMOTION_CALIBRATION,
) -> Dict[str, Any]:
    if path.exists():
        data = json.loads(path.read_text())
    else:
        data = build_official_promotion_calibration()
    return _validate_official_promotion_calibration(data, source_path=path)


def save_official_promotion_calibration(
    path: Path = DEFAULT_OFFICIAL_PROMOTION_CALIBRATION,
    calibration: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    data = _validate_official_promotion_calibration(
        calibration or build_official_promotion_calibration(),
        source_path=path,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True))
    return data


def _validate_official_promotion_calibration(
    data: Dict[str, Any],
    source_path: Path,
) -> Dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Official promotion calibration must be an object: {source_path}")
    data = dict(data)
    data.setdefault("schema_version", 1)
    floors = data.get("promotion_floors")
    if not isinstance(floors, dict):
        raise ValueError(f"Official promotion calibration missing promotion_floors: {source_path}")
    normalized_floors: Dict[str, float] = {}
    missing = [key for key in REQUIRED_PROMOTION_FLOOR_KEYS if key not in floors]
    if missing:
        raise ValueError(
            f"Official promotion calibration missing floor keys {missing}: {source_path}"
        )
    for key in REQUIRED_PROMOTION_FLOOR_KEYS:
        normalized_floors[key] = float(floors[key])
    data["promotion_floors"] = normalized_floors
    round_floors = data.get("round_promotion_floors")
    normalized_rounds: Dict[str, Dict[str, Any]] = {}
    if isinstance(round_floors, dict):
        for round_name, policy in round_floors.items():
            if not isinstance(policy, dict):
                raise ValueError(f"Official promotion calibration round policy must be an object for {round_name}: {source_path}")
            policy_floors = policy.get("promotion_floors", normalized_floors)
            if not isinstance(policy_floors, dict):
                raise ValueError(f"Official promotion calibration round floors must be an object for {round_name}: {source_path}")
            missing_round = [key for key in REQUIRED_PROMOTION_FLOOR_KEYS if key not in policy_floors]
            if missing_round:
                raise ValueError(
                    f"Official promotion calibration round {round_name} missing floor keys {missing_round}: {source_path}"
                )
            normalized_rounds[str(round_name).upper()] = {
                "promotion_floors": {key: float(policy_floors[key]) for key in REQUIRED_PROMOTION_FLOOR_KEYS},
                "require_baseline_delta": bool(policy.get("require_baseline_delta", False)),
                "require_official_fill_posterior": bool(policy.get("require_official_fill_posterior", False)),
            }
    if "ROUND_4" not in normalized_rounds:
        normalized_rounds["ROUND_4"] = {
            "promotion_floors": dict(ROUND4_PROMOTION_FLOORS),
            "require_baseline_delta": True,
            "require_official_fill_posterior": True,
        }
    if "ROUND_5" not in normalized_rounds:
        normalized_rounds["ROUND_5"] = {
            "promotion_floors": dict(ROUND5_PROMOTION_FLOORS),
            "require_baseline_delta": True,
            "require_official_fill_posterior": False,
        }
    data["round_promotion_floors"] = normalized_rounds
    return data


def promotion_policy_for_round(calibration: Dict[str, Any], round_name: Optional[str] = None) -> Dict[str, Any]:
    floors = dict(ROUND4_PROMOTION_FLOORS)
    if isinstance(calibration, dict) and isinstance(calibration.get("promotion_floors"), dict):
        floors.update({key: float(value) for key, value in calibration.get("promotion_floors", {}).items()})
    policy = {
        "round": str(round_name or "GLOBAL"),
        "promotion_floors": floors,
        "require_baseline_delta": False,
        "require_official_fill_posterior": False,
    }
    if not isinstance(calibration, dict) or not round_name:
        return policy
    round_policies = calibration.get("round_promotion_floors")
    if not isinstance(round_policies, dict):
        return policy
    normalized_round = str(round_name).upper()
    round_policy = round_policies.get(normalized_round)
    if not isinstance(round_policy, dict):
        return policy
    round_floors = round_policy.get("promotion_floors")
    if isinstance(round_floors, dict):
        policy["promotion_floors"] = {key: float(round_floors.get(key, policy["promotion_floors"].get(key, 0.0))) for key in REQUIRED_PROMOTION_FLOOR_KEYS}
    policy["round"] = normalized_round
    policy["require_baseline_delta"] = bool(round_policy.get("require_baseline_delta", False))
    policy["require_official_fill_posterior"] = bool(round_policy.get("require_official_fill_posterior", False))
    return policy
