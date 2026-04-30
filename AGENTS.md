# Agent Workflow

This file records the working rules I used while building and testing the Prosperity research stack. It is not official IMC guidance; it is the project operating manual for agent-assisted research.

## Plan First

- Use a written plan for any non-trivial task.
- Track that plan in `tasks/todo.md`.
- Include verification in the plan, not just implementation.
- If new evidence invalidates the plan, stop and re-plan instead of pushing through.
- Keep the implementation scoped to the smallest change that solves the task.

## Subagent Strategy

For every non-trivial task, explicitly decide whether subagents are useful before doing substantive work.

Default: use subagents when the task spans multiple files, subsystems, hypotheses, or verification paths.

Good bounded subagent roles:

- codebase scout: find relevant files, entry points, and local patterns
- root-cause investigator: inspect likely failure points and rank hypotheses
- verification reviewer: identify fast reliable checks and regression risks
- risk/limits reviewer: check position limits, aggregate exposure, and sign correctness
- market-mechanics reviewer: check fills, order-book assumptions, and exchange-rule alignment
- performance/timing reviewer: check runtime cost, allocations, logging, and live-path efficiency
- state-persistence reviewer: check `traderData`, statelessness assumptions, and serialization safety
- backtest/harness reviewer: check whether offline testing matches exchange behavior closely enough to trust

Each subagent should return:

- scope inspected
- files examined
- key findings
- concrete risks or regressions
- recommended next step
- commands/tests run, if any

The main thread keeps final synthesis and implementation decisions. Subagents gather evidence; they do not decide the release.

## Verification Before Done

- Never mark a task complete without proving it works.
- Prefer compile checks and focused tests before broad slow runs.
- Compare behavior before/after when a change could affect trading logic.
- For `algorithm.py`, run upload preflight before calling a candidate public or submission-ready.
- Record verification results in `tasks/todo.md`.

## Research Discipline

- Find root causes. Do not patch around them without naming the tradeoff.
- Keep negative evidence. Failed candidates are useful if the reason is recorded.
- Separate local replay evidence from official-run evidence.
- Decompose aggregate PnL by product when a candidate changes multiple sleeves.
- Treat passive-fill replay as scenario evidence until official fill denominators support it.
- Treat short official horizons and full live horizons as separate questions.

## Self-Improvement Loop

- After a correction, update `tasks/lessons.md` with the pattern.
- Write the lesson as a reusable rule, not a one-off apology.
- Re-read relevant lessons before large research or release-prep tasks.

## Public Release Hygiene

- Keep public docs readable by someone who did not watch the research unfold.
- Do not publish raw scratch logs, local absolute paths, bulky generated artifacts, or cache directories.
- Prefer curated summaries in `tasks/lessons.md` and `tasks/todo.md`.
- Use `.gitignore` to exclude generated candidates, replay output, official logs, caches, and large round data.
- Comments should explain intent, risk, and design choices; avoid narrating obvious syntax.
