# IMC Prosperity 4 Research Infrastructure

Final IMC Prosperity 4 placement: #1307, #350 in the US

This repository is my public write-up and code artifact from IMC Prosperity 4. The trading bot matters, but the main story is the research system around it: a local MCP server, durable experiment sessions, replay tooling, candidate registries, and an agentic/genetic-style loop for proposing, testing, keeping, and discarding ideas.

I treated the competition as a live lab for research infrastructure. The goal was not only to squeeze out one more leaderboard point, but to see how far I could push a workflow where humans, agents, generated variants, historical replays, and official-run evidence all fed into one auditable loop.

## What Is Here

- `algorithm.py` is the final Round 5 trader. It is heavily commented because the interesting part is not just the numbers, but the risk controls and model structure behind the orders.
- `prosperity_research/` contains the research service: session state, candidate registry, synthesis, promotion scoring, artifact normalization, and replay/report plumbing.
- `scripts/prosperity_research_mcp_server.py` exposes that service as a small stdio MCP server named `prosperityResearch`.
- `.agents/skills/prosperity-research-session/` is the repo-local agent workflow I used to run long research sessions consistently.
- `scripts/round*_replay.py` and related helpers are local replay and audit tools.
- `tasks/lessons.md` and `tasks/todo.md` are public-facing summaries of the process, not the raw scratch logs.

## Research Workflow

The loop was simple on purpose:

1. Start or resume a durable research session.
2. Propose candidate ideas from prior evidence, product mechanics, and failed experiments.
3. Materialize deterministic variants or agent-authored `algorithm.py` edits.
4. Replay candidates across discovery and holdout splits.
5. Penalize drawdown, limit issues, stale inventory, overfit product sleeves, and weak official translation.
6. Keep/discard evidence in a session artifact instead of relying on memory.
7. Promote only when local replay and official-run evidence agreed enough to justify risk.

That loop became the portfolio piece. It forced every idea to leave a trail: hypothesis, code identity, replay metrics, failure mode, and next action.

## MCP Server

The `prosperityResearch` MCP server wraps the research service in a tool/resource interface. It supports:

- durable sessions under `tasks/generated/sessions`
- compact polling for long detached operations
- candidate generation and replay orchestration
- session reports and browsable artifact resources
- official-run ingestion and promotion summaries
- cache reuse reports so repeated experiments do not pretend to be fresh evidence

The server is intentionally local-first. It uses stdio JSON-RPC, reads the workspace directly, and keeps artifacts on disk so long runs can be inspected even if a client disconnects.

Run the server directly:

```powershell
python scripts\prosperity_research_mcp_server.py
```

Run the CLI fallback:

```powershell
python scripts\prosperity_research_cli.py --help
```

## Trading Algorithm

The final trader is a compact Round 5 strategy built around:

- same-family residual fair-value models
- a small family-factor overlay
- lightweight regime filters persisted through `traderData`
- strict internal product caps below exchange limits
- explicit flatten windows
- final aggregate order validation before returning orders
- a tiny Pebbles lagger sleeve learned from generated research runs

I kept the live file self-contained because IMC submissions run in a restricted environment. No generated-candidate imports, local paths, or artifact dependencies are needed by `algorithm.py`.

## Verification

Useful local checks:

```powershell
python -m py_compile algorithm.py scripts\prosperity_research_mcp_server.py scripts\prosperity_research_cli.py
python -B -m pytest -q -p no:cacheprovider tests\test_algorithm_taker_probe.py tests\test_candidate_preflight.py tests\test_round4_replay.py tests\prosperity_research\test_research_loop_hardening.py
python scripts\preflight_candidates.py --paths algorithm.py --roots --output tasks\generated\public_release_preflight_algorithm.json --require-official-upload-safe
```

The root directory has a lot of historical scratch output in my local workspace. For public use, `.gitignore` keeps caches, generated candidates, replay artifacts, official logs, and large round CSVs out of version control.

## Why This Project Matters

This was a practical test of whether an agentic research loop can be made less hand-wavy. The system did not magically find alpha. It made the failures cheaper, the evidence harder to lose, and the next experiment easier to choose.

That is the part I am proud of: building a research workflow that could survive noisy data, stale hypotheses, transport timeouts, generated-code mistakes, overfit local winners, and the temptation to trust one lucky backtest.

If you have a questions, comments, or suggestions to improve this project, feel free to reach out to me at oio3@cornell.edu.

## License

MIT License. See `LICENSE`.
