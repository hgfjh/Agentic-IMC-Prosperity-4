import argparse
import contextlib
import io
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prosperity_research import ProsperityResearchService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Call local Prosperity research-session tools.")
    parser.add_argument("tool", help="Tool name to invoke.")
    parser.add_argument(
        "--input-json",
        default="{}",
        help="JSON payload for tool call.",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        default=None,
        help="Optional file containing JSON payload.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to write JSON response.",
    )
    return parser.parse_args()


def load_payload(args: argparse.Namespace) -> Dict[str, Any]:
    if args.input_file is not None:
        return json.loads(args.input_file.read_text())
    return json.loads(args.input_json)


def _payload_size(payload: Dict[str, Any]) -> int:
    try:
        return len(json.dumps(payload, sort_keys=True))
    except (TypeError, ValueError):
        return 0


def _agent_recipe_text_size(payload: Dict[str, Any]) -> int:
    total = 0
    for recipe in payload.get("agent_recipes") or []:
        if not isinstance(recipe, dict):
            continue
        total += len(str(recipe.get("source") or ""))
        total += len(str(recipe.get("unified_diff") or ""))
    return total


def _round5_sweep_config_count(payload: Dict[str, Any]) -> int:
    queue_share_count = len(list(payload.get("queue_shares") or [0.0, 0.25]))
    config_count = queue_share_count
    if bool(payload.get("include_taker", True)):
        config_count += 1
    if bool(payload.get("include_day4_q25", True)):
        config_count += 1
    return max(1, config_count)


def _should_auto_detach(tool: str, payload: Dict[str, Any]) -> bool:
    if "detach" in payload or payload.get("_internal_detached_worker"):
        return False
    if tool in {"continue_session", "run_alpha_autoresearch_loop"}:
        return True
    if tool == "run_algorithm_autoresearch_experiments":
        return (
            _payload_size(payload) >= 20000
            or _agent_recipe_text_size(payload) >= 12000
            or float(payload.get("fixed_time_budget_seconds") or 0.0) >= 120.0
            or float(payload.get("max_total_runtime_seconds") or 0.0) >= 120.0
            or int(payload.get("max_experiments") or 0) > 2
        )
    if tool == "run_round5_replay_batch":
        labels = [label for label in payload.get("candidate_labels") or [] if label]
        return bool(payload.get("session_id")) and len(labels) * _round5_sweep_config_count(payload) > 1
    return False


def apply_cli_auto_detach(tool: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if not _should_auto_detach(tool, payload):
        return payload
    detached = dict(payload)
    detached["detach"] = True
    return detached


def _clip_text(value: str, limit: int = 20000) -> str:
    if len(value) <= limit:
        return value
    truncated = len(value) - limit
    return f"{value[:limit]}\n...<truncated {truncated} chars>"


def _write_output(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True))


def _diagnostics_payload(
    args: argparse.Namespace,
    *,
    captured_stdout: str,
    captured_stderr: str,
) -> Dict[str, Any]:
    diagnostics: Dict[str, Any] = {
        "tool": args.tool,
        "cwd": str(ROOT),
        "python_executable": sys.executable,
    }
    if args.input_file is not None:
        diagnostics["input_file"] = str(args.input_file)
    if captured_stdout:
        diagnostics["captured_stdout"] = _clip_text(captured_stdout)
    if captured_stderr:
        diagnostics["captured_stderr"] = _clip_text(captured_stderr)
    return diagnostics


def _failure_payload(
    args: argparse.Namespace,
    exc: Exception,
    *,
    captured_stdout: str,
    captured_stderr: str,
) -> Dict[str, Any]:
    payload = {
        "ok": False,
        "tool": args.tool,
        "error": str(exc),
        "error_type": exc.__class__.__name__,
        "traceback": traceback.format_exc(),
        "diagnostics": _diagnostics_payload(
            args,
            captured_stdout=captured_stdout,
            captured_stderr=captured_stderr,
        ),
    }
    return payload


def _success_payload(
    args: argparse.Namespace,
    response: Any,
    *,
    captured_stdout: str,
    captured_stderr: str,
) -> Any:
    if not isinstance(response, dict):
        return response
    diagnostics = _diagnostics_payload(
        args,
        captured_stdout=captured_stdout,
        captured_stderr=captured_stderr,
    )
    if "captured_stdout" not in diagnostics and "captured_stderr" not in diagnostics:
        return response
    enriched = dict(response)
    enriched["_cli_diagnostics"] = diagnostics
    return enriched


def main() -> None:
    args = parse_args()
    captured_stdout = io.StringIO()
    captured_stderr = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
            payload = apply_cli_auto_detach(args.tool, load_payload(args))
            service = ProsperityResearchService()
            response = service.dispatch(args.tool, payload)
        serialized = json.dumps(response, indent=2, sort_keys=True)
        if args.output is not None:
            _write_output(
                args.output,
                _success_payload(
                    args,
                    response,
                    captured_stdout=captured_stdout.getvalue(),
                    captured_stderr=captured_stderr.getvalue(),
                ),
            )
        print(serialized)
    except Exception as exc:
        if args.output is not None:
            _write_output(
                args.output,
                _failure_payload(
                    args,
                    exc,
                    captured_stdout=captured_stdout.getvalue(),
                    captured_stderr=captured_stderr.getvalue(),
                ),
            )
        raise


if __name__ == "__main__":
    main()
