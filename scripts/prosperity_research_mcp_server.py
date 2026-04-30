"""Stdio MCP wrapper for the local Prosperity research service.

The heavy lifting lives in `prosperity_research.service`. This file is the
small protocol adapter that lets Codex/VS Code talk to that service through
JSON-RPC: list tools, call tools, browse read-only resources, and inspect
long-running detached operations.

It is intentionally local-first. Error payloads include arguments and
tracebacks because the server is meant for private research sessions, not as a
hosted multi-user API.
"""

import json
import mimetypes
import sys
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import quote, unquote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prosperity_research import ProsperityResearchService, list_public_tools

LATEST_PROTOCOL_VERSION = "2025-06-18"
LEGACY_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_PROTOCOL_VERSIONS = {
    LATEST_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSION,
}
REPORT_NAME_HINTS = ("report", "summary", "panel")


def _round5_sweep_config_count(arguments: Dict[str, Any]) -> int:
    """Estimate how many replay configurations a Round 5 batch will spawn."""
    queue_share_count = len(list(arguments.get("queue_shares") or [0.0, 0.25]))
    config_count = queue_share_count
    if bool(arguments.get("include_taker", True)):
        config_count += 1
    if bool(arguments.get("include_day4_q25", True)):
        config_count += 1
    return max(1, config_count)


class StdioJsonRpcServer:
    """Small JSON-RPC bridge over `ProsperityResearchService`.

    The server supports both newline-delimited JSON and MCP's Content-Length
    framing. Tests can instantiate this class directly, swap in a temporary
    service, and exercise protocol methods without starting a subprocess.
    """

    def __init__(self) -> None:
        """Create a server with the default on-disk research service."""
        self.service = ProsperityResearchService()
        self.protocol_version = LATEST_PROTOCOL_VERSION
        self.transport_mode = "jsonline"

    def run(self) -> None:
        """Read requests from stdin and write responses until the pipe closes."""
        while True:
            message = self._read_message()
            if message is None:
                return
            response = self._handle_message(message)
            if response is not None:
                self._write_message(response)

    def _handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Route one JSON-RPC message to the matching MCP operation."""
        method = message.get("method")
        request_id = message.get("id")
        params = message.get("params", {})
        try:
            if method == "initialize":
                requested_version = str(params.get("protocolVersion") or "").strip()
                self.protocol_version = self._negotiate_protocol_version(requested_version)
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": self.protocol_version,
                        "capabilities": {
                            "tools": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": True},
                        },
                        "serverInfo": {
                            "name": "prosperityResearch",
                            "version": "0.1.0",
                        },
                    },
                }
            if method == "notifications/initialized":
                return None
            if method == "ping":
                return {"jsonrpc": "2.0", "id": request_id, "result": {}}
            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"tools": list_public_tools()},
                }
            if method == "resources/list":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"resources": self._list_resources()},
                }
            if method == "resources/templates/list":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"resourceTemplates": self._list_resource_templates()},
                }
            if method == "resources/read":
                return {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"contents": [self._read_resource(str(params["uri"]))]},
                }
            if method == "tools/call":
                return self._handle_tool_call(request_id, params)
            raise ValueError(f"Unsupported method: {method}")
        except Exception as exc:  # pragma: no cover - defensive protocol handling
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {
                    "code": -32000,
                    "message": str(exc),
                },
            }

    def _read_message(self) -> Optional[Dict[str, Any]]:
        """Read either JSON-line messages or Content-Length framed messages."""
        while True:
            first_line = sys.stdin.buffer.readline()
            if not first_line:
                return None
            if first_line in (b"\r\n", b"\n"):
                break
            stripped = first_line.lstrip()
            if stripped.startswith(b"{"):
                self.transport_mode = "jsonline"
                return json.loads(first_line.decode("utf-8-sig"))
            self.transport_mode = "content-length"
            return self._read_content_length_message(first_line)

    def _read_content_length_message(self, first_line: bytes) -> Dict[str, Any]:
        """Read one MCP Content-Length framed request body."""
        content_length = None
        line = first_line
        while True:
            header = line.decode("utf-8").strip()
            if header.lower().startswith("content-length:"):
                content_length = int(header.split(":", 1)[1].strip())
            line = sys.stdin.buffer.readline()
            if not line:
                break
            if line in (b"\r\n", b"\n"):
                break

        if content_length is None:
            raise ValueError("Missing Content-Length header")

        body = sys.stdin.buffer.read(content_length)
        return json.loads(body.decode("utf-8"))

    def _write_message(self, payload: Dict[str, Any]) -> None:
        """Write a response using the same framing style the client used."""
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if self.transport_mode == "content-length":
            sys.stdout.buffer.write(f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8"))
            sys.stdout.buffer.write(body)
        else:
            sys.stdout.buffer.write(body + b"\n")
        sys.stdout.buffer.flush()

    def _negotiate_protocol_version(self, requested_version: str) -> str:
        """Use the requested MCP version when supported, else the newest local one."""
        if requested_version in SUPPORTED_PROTOCOL_VERSIONS:
            return requested_version
        return LATEST_PROTOCOL_VERSION

    def _list_resources(self) -> list[dict[str, Any]]:
        """Expose read-only observability resources for sessions and artifacts.

        Tools mutate session state; resources make it cheap to inspect the same
        state without launching more work. That distinction kept long research
        loops debuggable when a client timed out.
        """
        resources = [
            {
                "uri": "prosperityResearch://config",
                "name": "prosperityResearch config",
                "mimeType": "application/json",
                "description": "Server root, session root, and exposed tool counts.",
            },
            {
                "uri": "prosperityResearch://sessions",
                "name": "prosperityResearch sessions",
                "mimeType": "application/json",
                "description": "Known session manifests with concise status metadata.",
            },
            {
                "uri": "prosperityResearch://cache_reuse",
                "name": "prosperityResearch cache reuse",
                "mimeType": "application/json",
                "description": "Cross-session exact-evaluation cache reuse report.",
            },
            {
                "uri": "prosperityResearch://cache_observability",
                "name": "prosperityResearch cache observability",
                "mimeType": "application/json",
                "description": "Read-only artifact-cache health, stale/orphaned counts, and reclaimable bytes.",
            },
            {
                "uri": "prosperityResearch://alpha_autoresearch_protocol",
                "name": "Alpha autoresearch protocol",
                "mimeType": "application/json",
                "description": "Karpathy-inspired fixed-budget alpha loop policy, OOS gates, and keep/discard scoring contract.",
            },
            {
                "uri": "prosperityResearch://round3/context",
                "name": "Round 3 research context",
                "mimeType": "application/json",
                "description": "ROUND_3 data summary, latest official-log attribution, replay artifact catalog, and research recommendations.",
            },
            {
                "uri": "prosperityResearch://round3/official_logs",
                "name": "Round 3 official logs",
                "mimeType": "application/json",
                "description": "Product-agnostic summaries for latest Round 3 official runs.",
            },
            {
                "uri": "prosperityResearch://round3/generated_replays",
                "name": "Round 3 generated replays",
                "mimeType": "application/json",
                "description": "Catalog of recent Round 3 replay artifacts under tasks/generated.",
            },
            {
                "uri": "prosperityResearch://round4/counterparty_context",
                "name": "Round 4 counterparty context",
                "mimeType": "application/json",
                "description": "ROUND_4 buyer/seller identity summary, high-value participants, and replay gate policy.",
            },
        ]
        for manifest_path in sorted(self.service.store.root.glob("*/manifest.json")):
            session_id = manifest_path.parent.name
            resources.append(
                {
                    "uri": f"prosperityResearch://session/{session_id}",
                    "name": f"Session manifest {session_id}",
                    "mimeType": "application/json",
                    "description": "Full durable session manifest snapshot.",
                }
            )
            resources.append(
                {
                    "uri": f"prosperityResearch://session_status/{session_id}",
                    "name": f"Session status {session_id}",
                    "mimeType": "application/json",
                    "description": "Compact session status snapshot for lightweight polling.",
                }
            )
            resources.append(
                {
                    "uri": f"prosperityResearch://session_reports/{session_id}",
                    "name": f"Session reports {session_id}",
                    "mimeType": "application/json",
                    "description": "Catalog of live and persisted reports for a session.",
                }
            )
            resources.append(
                {
                    "uri": f"prosperityResearch://session_artifacts/{session_id}",
                    "name": f"Session artifacts {session_id}",
                    "mimeType": "application/json",
                    "description": "Catalog of browsable session artifact files and external references.",
                }
            )
            resources.append(
                {
                    "uri": f"prosperityResearch://session_diagnostics/{session_id}",
                    "name": f"Session diagnostics {session_id}",
                    "mimeType": "application/json",
                    "description": "Status plus detached-operation diagnostics and resource hints.",
                }
            )
        return resources

    def _list_resource_templates(self) -> list[dict[str, Any]]:
        """Describe parameterized resources clients may request later."""
        return [
            {
                "uriTemplate": "prosperityResearch://session/{session_id}",
                "name": "Session manifest",
                "mimeType": "application/json",
                "description": "Read a specific persisted session manifest by session id.",
            },
            {
                "uriTemplate": "prosperityResearch://session_status/{session_id}",
                "name": "Session status",
                "mimeType": "application/json",
                "description": "Read a compact status snapshot by session id.",
            },
            {
                "uriTemplate": "prosperityResearch://session_report/{session_id}/{format}",
                "name": "Session report",
                "mimeType": "text/markdown",
                "description": "Render a live session report in `markdown` or `json` format.",
            },
            {
                "uriTemplate": "prosperityResearch://session_reports/{session_id}",
                "name": "Session reports catalog",
                "mimeType": "application/json",
                "description": "List live report URIs and persisted report-like artifacts for one session.",
            },
            {
                "uriTemplate": "prosperityResearch://session_artifacts/{session_id}",
                "name": "Session artifacts catalog",
                "mimeType": "application/json",
                "description": "List browsable artifact URIs and external artifact references for one session.",
            },
            {
                "uriTemplate": "prosperityResearch://session_diagnostics/{session_id}",
                "name": "Session diagnostics",
                "mimeType": "application/json",
                "description": "Read current session diagnostics, including detached worker output when present.",
            },
            {
                "uriTemplate": "prosperityResearch://artifact/{session_id}/{artifact_name}",
                "name": "Session artifact file",
                "mimeType": "application/json",
                "description": "Read a specific artifact under a session artifact directory. URL-encode `artifact_name`.",
            },
            {
                "uriTemplate": "prosperityResearch://cache_reuse/{limit}",
                "name": "Cache reuse report",
                "mimeType": "application/json",
                "description": "Read cross-session exact-evaluation cache reuse report. Limit is capped for safe browsing.",
            },
            {
                "uriTemplate": "prosperityResearch://cache_observability/{limit}",
                "name": "Cache observability report",
                "mimeType": "application/json",
                "description": "Read cache health/stale/reclaimable-byte report without pruning. Limit is capped for safe browsing.",
            },
            {
                "uriTemplate": "prosperityResearch://round3/context/{latest}",
                "name": "Round 3 context",
                "mimeType": "application/json",
                "description": "Read Round 3 data/log/replay context. Latest is capped for safe browsing.",
            },
            {
                "uriTemplate": "prosperityResearch://round3/official_logs/{latest}",
                "name": "Round 3 official logs",
                "mimeType": "application/json",
                "description": "Read latest Round 3 official log summaries. Latest is capped for safe browsing.",
            },
            {
                "uriTemplate": "prosperityResearch://round4/counterparty_context",
                "name": "Round 4 counterparty context",
                "mimeType": "application/json",
                "description": "Read Round 4 buyer/seller identity summary and replay gate policy.",
            },
        ]

    def _read_resource(self, uri: str) -> dict[str, Any]:
        """Resolve one prosperityResearch resource URI into text content."""
        mime_type = "application/json"
        if uri == "prosperityResearch://config":
            payload = {
                "root": str(ROOT),
                "session_root": str(self.service.store.root),
                "tool_count": len(list_public_tools()),
                "protocol_versions": sorted(SUPPORTED_PROTOCOL_VERSIONS),
            }
        elif uri == "prosperityResearch://sessions":
            sessions = []
            for manifest_path in sorted(self.service.store.root.glob("*/manifest.json")):
                session_id = manifest_path.parent.name
                data = self.service.get_compact_session_status({"session_id": session_id})
                sessions.append(
                    {
                        "session_id": data.get("session_id"),
                        "status": data.get("status"),
                        "session_role": data.get("session_role", "mixed"),
                        "next_action": data.get("next_action"),
                        "latest_eval_source": data.get("latest_eval_source"),
                        "claim_ready": data.get("claim_ready"),
                        "active_operation": data.get("active_operation"),
                    }
                )
            payload = {"sessions": sessions}
        elif uri == "prosperityResearch://cache_reuse":
            payload = self._cache_reuse_payload(None)
        elif uri.startswith("prosperityResearch://cache_reuse/"):
            payload = self._cache_reuse_payload(uri.rsplit("/", 1)[-1])
        elif uri == "prosperityResearch://cache_observability":
            payload = self._cache_observability_payload(None)
        elif uri.startswith("prosperityResearch://cache_observability/"):
            payload = self._cache_observability_payload(uri.rsplit("/", 1)[-1])
        elif uri == "prosperityResearch://alpha_autoresearch_protocol":
            payload = self._alpha_autoresearch_protocol_payload()
        elif uri == "prosperityResearch://round3/context":
            payload = self._round3_context_payload(None)
        elif uri.startswith("prosperityResearch://round3/context/"):
            payload = self._round3_context_payload(uri.rsplit("/", 1)[-1])
        elif uri == "prosperityResearch://round3/official_logs":
            payload = self._round3_official_logs_payload(None)
        elif uri.startswith("prosperityResearch://round3/official_logs/"):
            payload = self._round3_official_logs_payload(uri.rsplit("/", 1)[-1])
        elif uri == "prosperityResearch://round3/generated_replays":
            payload = self.service.get_round3_context({"latest": 5}).get("replay_artifacts", {})
        elif uri == "prosperityResearch://round4/counterparty_context":
            payload = self._round4_counterparty_context_payload()
        elif uri.startswith("prosperityResearch://session_status/"):
            session_id = uri.rsplit("/", 1)[-1]
            payload = self.service.get_compact_session_status({"session_id": session_id})
        elif uri.startswith("prosperityResearch://session_diagnostics/"):
            session_id = uri.rsplit("/", 1)[-1]
            payload = self._session_diagnostics_payload(session_id)
        elif uri.startswith("prosperityResearch://session_reports/"):
            session_id = uri.rsplit("/", 1)[-1]
            payload = self._session_reports_payload(session_id)
        elif uri.startswith("prosperityResearch://session_artifacts/"):
            session_id = uri.rsplit("/", 1)[-1]
            payload = self._session_artifacts_payload(session_id)
        elif uri.startswith("prosperityResearch://session_report/"):
            parts = uri.split("/")
            if len(parts) < 5:
                raise ValueError(f"Invalid session report resource: {uri}")
            session_id = parts[-2]
            report_format = parts[-1]
            report_payload = self.service.export_session_report({"session_id": session_id, "format": report_format})
            mime_type = "text/markdown" if report_format == "markdown" else "application/json"
            payload = report_payload["report"]
            if report_format == "json":
                try:
                    payload = json.loads(str(payload))
                except json.JSONDecodeError:
                    pass
        elif uri.startswith("prosperityResearch://artifact/"):
            payload, mime_type = self._artifact_resource_payload(uri)
        elif uri.startswith("prosperityResearch://session/"):
            session_id = uri.rsplit("/", 1)[-1]
            manifest_path = self.service.store.session_path(session_id)
            if not manifest_path.exists():
                raise ValueError(f"Unknown session resource: {uri}")
            payload = json.loads(manifest_path.read_text())
        else:
            raise ValueError(f"Unknown resource uri: {uri}")

        return {
            "uri": uri,
            "mimeType": mime_type,
            "text": self._serialize_resource_payload(payload, mime_type),
        }

    def _handle_tool_call(self, request_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a public tool call and wrap the service result for MCP.

        Expensive research/replay tools are detached by default so the MCP
        transport can return quickly while artifacts continue to land on disk.
        """
        tool_name = str(params["name"])
        arguments = dict(params.get("arguments", {}))
        if (
            tool_name in {"continue_session", "run_alpha_autoresearch_loop", "run_algorithm_autoresearch_experiments"}
            and "detach" not in arguments
            and not arguments.get("_internal_detached_worker")
        ):
            arguments["detach"] = True
        if (
            tool_name == "run_round5_replay_batch"
            and "detach" not in arguments
            and not arguments.get("_internal_detached_worker")
            and arguments.get("session_id")
            and len(list(arguments.get("candidate_labels") or [])) * _round5_sweep_config_count(arguments) > 1
        ):
            arguments["detach"] = True
        try:
            result = self.service.dispatch(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(result, indent=2, sort_keys=True),
                        }
                    ],
                    "isError": False,
                },
            }
        except Exception as exc:
            error_payload = {
                "ok": False,
                "tool": tool_name,
                "arguments": arguments,
                "error": str(exc),
                "error_type": exc.__class__.__name__,
                "traceback": traceback.format_exc(),
                "resource_hints": self._resource_hints(arguments.get("session_id")),
            }
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(error_payload, indent=2, sort_keys=True),
                        }
                    ],
                    "isError": True,
                },
            }

    def _serialize_resource_payload(self, payload: Any, mime_type: str) -> str:
        """Render JSON resources nicely while leaving markdown/text alone."""
        if isinstance(payload, str) and mime_type != "application/json":
            return payload
        return json.dumps(payload, indent=2, sort_keys=True)

    def _resource_hints(self, session_id: Any) -> list[str]:
        """Return the most useful follow-up resources for a session id."""
        if not session_id:
            return []
        session_value = str(session_id)
        return [
            f"prosperityResearch://session_status/{session_value}",
            f"prosperityResearch://session/{session_value}",
            f"prosperityResearch://session_reports/{session_value}",
            f"prosperityResearch://session_artifacts/{session_value}",
            f"prosperityResearch://session_diagnostics/{session_value}",
            "prosperityResearch://alpha_autoresearch_protocol",
            "prosperityResearch://cache_reuse",
            "prosperityResearch://cache_observability",
            "prosperityResearch://round3/context",
            "prosperityResearch://round3/official_logs",
            "prosperityResearch://round3/generated_replays",
            "prosperityResearch://round4/counterparty_context",
        ]

    def _cache_reuse_payload(self, limit_text: Optional[str]) -> Dict[str, Any]:
        """Return cache reuse summary with a URL-safe optional limit."""
        limit = 20
        if limit_text:
            try:
                limit = int(unquote(limit_text))
            except ValueError:
                raise ValueError(f"Invalid cache reuse limit: {limit_text}")
        limit = max(1, min(100, limit))
        return self.service.report_cache_reuse({"limit": limit, "prune": False})

    def _cache_observability_payload(self, limit_text: Optional[str]) -> Dict[str, Any]:
        """Return artifact-cache health without pruning anything."""
        limit = 20
        if limit_text:
            try:
                limit = int(unquote(limit_text))
            except ValueError:
                raise ValueError(f"Invalid cache observability limit: {limit_text}")
        limit = max(1, min(100, limit))
        return self.service.report_cache_observability({"limit": limit, "budget_seconds": 3600})

    def _alpha_autoresearch_protocol_payload(self) -> Dict[str, Any]:
        """Document the fixed-budget alpha research policy exposed as a resource."""
        return {
            "protocol_kind": "alpha_autoresearch_oos_v1",
            "inspired_by": "https://github.com/karpathy/autoresearch",
            "borrowed_constraints": [
                "fixed per-iteration time budget",
                "constrained action surface",
                "append-only results log",
                "simple keep/discard decision",
                "human-readable research program",
            ],
            "alpha_hardening": [
                "discovery split feeds cheap idea-library screening",
                "holdout split feeds round-aware promotion gate",
                "Round 3 uses replay plus official-context gates, not legacy Pepper/Osmium evals",
                "Round 4 reuses Round 3 product-surface priors but requires buyer/seller counterparty gates",
                "Round 4 market_trades must be lagged by at least one tick to avoid same-tick leakage",
                "Round 5 uses all-product replay on day 2/3 discovery plus day 4 holdout; official test logs are short-horizon and do not currently expose tradeHistory",
                "algorithm.py experiments can materialize agent-authored source/unified-diff recipes or deterministic variants, then rank PnL, Sharpe, Sortino, drawdown, and holdout safety when replay validation is enabled",
                "outer agents must loop: propose fresh agent_recipes, validate under remaining fixed budget, read artifact, update hypothesis, repeat until budget exhausted",
                "robust score penalizes drawdown, failed q1, OOS rejection, vetoes, and official negatives",
                "autonomous replay lanes require concrete candidate labels; implicit algorithm.py fallback is disabled",
                "tight-budget loops stop on empty generated labels, repeated replay fingerprints, or repeated algorithm-cache fingerprints, then relaunch with wider generator plus bounded algorithm experiments",
                "cache observability is guarded inside one-hour budgets; use compact status and eval-cache preflight for loop steering",
                "discard never deletes negative evidence",
            ],
            "primary_tool": "run_alpha_autoresearch_loop",
            "bounded_experiment_tool": "run_algorithm_autoresearch_experiments",
            "direct_algorithm_variation": {
                "tool": "run_algorithm_autoresearch_experiments",
                "agent_recipes": "supply label plus full source or unified_diff against algorithm.py for agent-authored experiments",
                "research_program": "optional program.md-style instructions logged with the artifact",
                "fixed_time_budget_seconds": "sets fixed validation budget for the call unless explicit timeout fields override it",
                "materialize_only": "set true to create variants without replay",
                "validation": "leave materialize_only false to validate variants on Round 3/4/5 historical replay splits and record keep/discard ratchet",
            },
            "continuous_agent_budget_loop": {
                "owner": "outer_llm_agent",
                "required": True,
                "loop": [
                    "set wall-clock deadline from user budget",
                    "draft fresh agent_recipes from prior artifacts and lessons",
                    "call run_algorithm_autoresearch_experiments with fixed_time_budget_seconds bounded by remaining time",
                    "read artifact_path, ratchet, kept/discarded labels, and errors",
                    "generate next non-duplicate recipe from evidence",
                    "stop only when remaining budget is below next validation slice or user cancels",
                ],
                "anti_patterns": [
                    "single agent_recipes call then final answer while budget remains",
                    "repeating same recipe after dedup hit",
                    "using deterministic variant_labels as substitute for agent-authored hypotheses",
                ],
            },
            "metric": "robust_candidate_score",
            "default_oos_splits": {
                "ROUND_1": {"discovery_days": ["day_-2", "day_-1"], "holdout_days": ["day_0"]},
                "ROUND_2": {"discovery_days": ["day_-1", "day_0"], "holdout_days": ["day_1"]},
                "ROUND_3": {"gate": "round3_replay_batch_and_official_context"},
                "ROUND_4": {
                    "discovery_days": ["day_1", "day_2"],
                    "holdout_days": ["day_3"],
                    "gate": "round4_counterparty_replay_batch",
                    "market_trade_lag": 1,
                },
                "ROUND_5": {
                    "discovery_days": ["day_2", "day_3"],
                    "holdout_days": ["day_4"],
                    "gate": "round5_all_product_replay_batch",
                    "market_trade_lag": 1,
                    "official_short_timestamp_max": 99900,
                    "full_live_timestamp_max": 999900,
                },
            },
        }

    def _round3_context_payload(self, latest_text: Optional[str]) -> Dict[str, Any]:
        """Return compact Round 3 replay/log context."""
        latest = self._safe_resource_limit(latest_text, default=5, upper=20)
        return self.service.get_round3_context({"latest": latest})

    def _round3_official_logs_payload(self, latest_text: Optional[str]) -> Dict[str, Any]:
        """Return latest Round 3 official-log summaries."""
        latest = self._safe_resource_limit(latest_text, default=5, upper=50)
        return self.service.score_round3_official_logs({"latest": latest})

    def _round4_counterparty_context_payload(self) -> Dict[str, Any]:
        """Return Round 4 counterparty priors and replay gate policy."""
        return self.service._round4_counterparty_context()

    def _safe_resource_limit(self, limit_text: Optional[str], *, default: int, upper: int) -> int:
        """Parse a resource limit and keep it inside a safe browsing bound."""
        limit = default
        if limit_text:
            try:
                limit = int(unquote(limit_text))
            except ValueError:
                raise ValueError(f"Invalid resource limit: {limit_text}")
        return max(1, min(upper, limit))

    def _session_manifest_path(self, session_id: str) -> Path:
        """Return the manifest path or fail with a client-readable error."""
        manifest_path = self.service.store.session_path(session_id)
        if not manifest_path.exists():
            raise ValueError(f"Unknown session id: {session_id}")
        return manifest_path

    def _load_session_manifest(self, session_id: str) -> Dict[str, Any]:
        """Load a session manifest from disk."""
        return json.loads(self._session_manifest_path(session_id).read_text())

    def _session_artifact_dir(self, session_id: str) -> Path:
        """Return the resolved artifact directory for one session."""
        return self.service.store.artifact_dir(session_id).resolve()

    def _iter_session_artifacts(self, session_id: str) -> list[Path]:
        """List files beneath a session artifact directory."""
        artifact_dir = self._session_artifact_dir(session_id)
        if not artifact_dir.exists():
            return []
        return sorted(path for path in artifact_dir.rglob("*") if path.is_file())

    def _timestamp(self, path: Path) -> str:
        """Format a file mtime as an ISO UTC string."""
        return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat().replace("+00:00", "Z")

    def _detect_mime_type(self, path: Path) -> str:
        """Pick a useful mime type for artifact resources."""
        if path.suffix.lower() == ".json":
            return "application/json"
        guessed, _ = mimetypes.guess_type(path.name)
        return guessed or "text/plain"

    def _referenced_artifact_map(self, manifest: Dict[str, Any]) -> dict[str, list[str]]:
        """Map artifact paths back to manifest fields that reference them."""
        referenced: dict[str, list[str]] = {}

        def add_reference(path_value: Any, source: str) -> None:
            if not path_value:
                return
            try:
                resolved = str(Path(str(path_value)).resolve())
            except OSError:
                return
            referenced.setdefault(resolved, []).append(source)

        evidence = manifest.get("evidence_snapshots", {})
        if isinstance(evidence, dict):
            for snapshot_key, snapshot_value in evidence.items():
                if not isinstance(snapshot_value, dict):
                    continue
                artifact_paths = snapshot_value.get("artifact_paths", {})
                if isinstance(artifact_paths, dict):
                    for artifact_key, raw_path in artifact_paths.items():
                        add_reference(raw_path, f"evidence_snapshots.{snapshot_key}.{artifact_key}")
                add_reference(snapshot_value.get("artifact_path"), f"evidence_snapshots.{snapshot_key}.artifact_path")
                add_reference(snapshot_value.get("output_path"), f"evidence_snapshots.{snapshot_key}.output_path")
        experiments = manifest.get("experiments", [])
        if isinstance(experiments, list):
            for index, experiment in enumerate(experiments):
                if not isinstance(experiment, dict):
                    continue
                artifact_paths = experiment.get("artifact_paths", {})
                if isinstance(artifact_paths, dict):
                    for artifact_key, raw_path in artifact_paths.items():
                        add_reference(raw_path, f"experiments[{index}].artifact_paths.{artifact_key}")
        return referenced

    def _artifact_entry(
        self,
        session_id: str,
        path: Path,
        *,
        referenced_by: list[str],
    ) -> Dict[str, Any]:
        """Build one catalog row for a session artifact file."""
        artifact_dir = self._session_artifact_dir(session_id)
        relative_path = path.relative_to(artifact_dir).as_posix()
        return {
            "artifact_name": relative_path,
            "artifact_uri": f"prosperityResearch://artifact/{session_id}/{quote(relative_path, safe='')}",
            "mime_type": self._detect_mime_type(path),
            "size_bytes": path.stat().st_size,
            "modified_at": self._timestamp(path),
            "is_report_like": any(hint in path.name.lower() for hint in REPORT_NAME_HINTS),
            "referenced_by": referenced_by,
        }

    def _session_artifact_catalog(self, session_id: str) -> Dict[str, Any]:
        """Build a browsable artifact catalog plus external references."""
        manifest = self._load_session_manifest(session_id)
        referenced_map = self._referenced_artifact_map(manifest)
        artifact_dir = self._session_artifact_dir(session_id)
        artifacts = []
        for path in self._iter_session_artifacts(session_id):
            artifacts.append(
                self._artifact_entry(
                    session_id,
                    path,
                    referenced_by=sorted(referenced_map.get(str(path.resolve()), [])),
                )
            )
        external_references = []
        for resolved_path, sources in sorted(referenced_map.items()):
            try:
                Path(resolved_path).relative_to(artifact_dir)
                continue
            except ValueError:
                pass
            external_references.append({"path": resolved_path, "referenced_by": sorted(sources)})
        return {
            "session_id": session_id,
            "artifact_dir": str(artifact_dir),
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "external_references": external_references,
        }

    def _session_artifacts_payload(self, session_id: str) -> Dict[str, Any]:
        """Resource payload for `session_artifacts`."""
        return self._session_artifact_catalog(session_id)

    def _session_reports_payload(self, session_id: str) -> Dict[str, Any]:
        """List live report resources and report-like artifact files."""
        self._session_manifest_path(session_id)
        catalog = self._session_artifact_catalog(session_id)
        reports = [
            {
                "name": "Live markdown session report",
                "uri": f"prosperityResearch://session_report/{session_id}/markdown",
                "mime_type": "text/markdown",
                "kind": "live_export",
            },
            {
                "name": "Live json session report",
                "uri": f"prosperityResearch://session_report/{session_id}/json",
                "mime_type": "application/json",
                "kind": "live_export",
            },
        ]
        for artifact in catalog["artifacts"]:
            name = str(artifact.get("artifact_name") or "")
            if artifact.get("is_report_like") or name.endswith(".md"):
                reports.append(
                    {
                        "name": name,
                        "uri": artifact.get("artifact_uri"),
                        "mime_type": artifact.get("mime_type"),
                        "kind": "artifact",
                        "referenced_by": artifact.get("referenced_by", []),
                        "modified_at": artifact.get("modified_at"),
                    }
                )
        return {
            "session_id": session_id,
            "report_count": len(reports),
            "reports": reports,
        }

    def _read_operation_output(self, output_path: Any) -> Any:
        """Best-effort read of a detached worker output file."""
        if not output_path:
            return None
        path = Path(str(output_path))
        if not path.exists():
            return {"path": str(path), "exists": False}
        text = path.read_text()
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return {"path": str(path), "exists": True, "text": text}
        return payload

    def _session_diagnostics_payload(self, session_id: str) -> Dict[str, Any]:
        """Return compact session status plus detached-operation output."""
        status = self.service.get_session_status({"session_id": session_id, "include_details": True})
        active_operation = status.get("active_operation")
        output_payload = self._read_operation_output(active_operation.get("output_path") if isinstance(active_operation, dict) else None)
        return {
            "session_id": session_id,
            "status": status.get("status"),
            "next_action": status.get("next_action"),
            "last_summary": status.get("last_summary"),
            "active_operation": active_operation,
            "active_operation_output": output_payload,
            "resource_hints": self._resource_hints(session_id),
        }

    def _resolve_session_artifact_path(self, session_id: str, encoded_name: str) -> Path:
        """Resolve a URL-encoded artifact name without allowing path escape."""
        artifact_dir = self._session_artifact_dir(session_id)
        relative_name = unquote(encoded_name)
        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Invalid artifact path: {relative_name}")
        resolved_path = (artifact_dir / relative_path).resolve()
        try:
            resolved_path.relative_to(artifact_dir)
        except ValueError as exc:
            raise ValueError(f"Artifact path escapes session directory: {relative_name}") from exc
        if not resolved_path.exists() or not resolved_path.is_file():
            raise ValueError(f"Unknown session artifact: {session_id}/{relative_name}")
        return resolved_path

    def _artifact_resource_payload(self, uri: str) -> tuple[Any, str]:
        """Read one artifact resource as JSON when possible, otherwise text."""
        prefix = "prosperityResearch://artifact/"
        suffix = uri[len(prefix) :]
        session_id, separator, encoded_name = suffix.partition("/")
        if not separator or not encoded_name:
            raise ValueError(f"Invalid artifact resource: {uri}")
        artifact_path = self._resolve_session_artifact_path(session_id, encoded_name)
        mime_type = self._detect_mime_type(artifact_path)
        text = artifact_path.read_text()
        if mime_type == "application/json":
            try:
                return json.loads(text), mime_type
            except json.JSONDecodeError:
                pass
        return text, mime_type


def main() -> None:
    """Run the stdio server."""
    StdioJsonRpcServer().run()


if __name__ == "__main__":
    main()
