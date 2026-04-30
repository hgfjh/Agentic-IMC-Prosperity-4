# Architecture

This project has two main halves:

1. A self-contained IMC Prosperity trader in `algorithm.py`.
2. A local research platform that generated, replayed, scored, and archived candidate ideas around that trader.

The trader is intentionally small enough to upload. The research platform is intentionally much bigger, because its job was to make experimentation repeatable instead of heroic.

## High-Level Flow

```text
agent / human hypothesis
        |
        v
prosperityResearch MCP server
        |
        v
research service -> candidate registry -> generated variants
        |
        v
round replay / preflight / official-log scoring
        |
        v
session artifacts, keep/discard ratchet, patch plan
        |
        v
algorithm.py
```

## `algorithm.py`

`algorithm.py` is the uploaded trader. It has no dependency on generated candidates, local artifact paths, or the research service.

The live strategy follows this tick-level path:

1. Read `TradingState`.
2. Normalize each visible order book into a `Snapshot`.
3. Estimate fair values from same-family residual models.
4. Blend in a small family-factor signal where useful.
5. Update compact product/family regime filters in `traderData`.
6. Build candidate orders from model edge, order-flow pressure, regime state, and internal caps.
7. Add the separate Pebbles lagger sleeve.
8. Clip aggregate order exposure against exchange limits.
9. Return `(orders, conversions, traderData)`.

The file is heavily commented because the strategy is a public artifact. The comments focus on why a guard exists, what a model is supposed to represent, and where live exchange risk is clipped.

## Research Service

`prosperity_research/` is the library behind the workflow.

Important modules:

- `service.py`: orchestration layer for sessions, replay calls, candidate experiments, detached operations, and promotion decisions.
- `session_store.py`: durable session manifests and artifact storage.
- `research_history.py`: cross-session evidence and cache identity.
- `candidate_registry.py`: labels, source paths, generated metadata, and candidate lookup.
- `candidate_preflight.py`: upload-safety checks for candidate files.
- `synthesizer.py`: deterministic candidate generation and mutation-style variant creation.
- `promotion.py`: promotion gates and summary logic.
- `contracts.py`: public MCP tool schemas.
- `normalizers.py`: artifact normalization so reports can be compared across scripts.

The service treats negative evidence as useful. A failed idea should still leave a record that says what was tried, how it failed, and whether the failure came from alpha, mechanics, risk, or tooling.

## MCP Server

`scripts/prosperity_research_mcp_server.py` wraps the service as a stdio JSON-RPC MCP server.

The wrapper stays deliberately thin:

- protocol negotiation
- `tools/list`
- `tools/call`
- read-only resources for config, sessions, reports, artifacts, and protocol notes
- compact diagnostics for long detached operations
- automatic detaching for expensive replay/research calls

This separation kept the research code testable without needing an MCP client. Unit tests can instantiate `StdioJsonRpcServer`, swap in a temporary `ProsperityResearchService`, and call the protocol handlers directly.

## Repo-Local Skill

`.agents/skills/prosperity-research-session/SKILL.md` documents the operator workflow for long research sessions.

The skill exists because the hardest failures were procedural:

- stopping before the time budget was actually used
- retrying long MCP calls before checking persisted artifacts
- replaying stale labels and calling it new evidence
- promoting a local backtest winner without official-log context
- forgetting to split generator work from evaluation work

The skill turns those scars into a repeatable checklist.

## Artifacts And State

Local research output is written under `tasks/generated/` and ignored for public version control. In my working copy that directory contains sessions, replay outputs, generated candidates, and official-run analysis.

Public docs keep only the lessons and process summaries:

- `tasks/lessons.md`: curated lessons learned.
- `tasks/todo.md`: public release-prep checklist and verification notes.

The raw artifact tree is useful during active research, but it is too large and too noisy to be the public face of the project.

## Verification Layers

The project uses several increasingly expensive checks:

- Python compile checks for the trader, MCP server, CLI, and library modules.
- Unit tests for candidate preflight, replay assumptions, MCP resources, session hardening, and algorithm probes.
- Upload-safety preflight for `algorithm.py`.
- Round replay scripts for candidate behavior.
- Official-run log parsing when available.

The important habit is not one specific test command. It is the gate shape: every promoted idea needs code identity, replay evidence, risk checks, and a reason it should survive outside the local harness.
