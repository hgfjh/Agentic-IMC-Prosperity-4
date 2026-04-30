# Lessons Learned

This is the public version of the research notebook. The raw working log was much larger, full of artifact ids, local paths, dead ends, and half-finished hypotheses. For a public portfolio repo, the useful part is the pattern behind those notes.

## Research Process

- Treat a research budget as a contract. If the user or plan says two hours, keep generating fresh evidence until the time is spent, a real blocker appears, or the goal changes.
- Keep a coverage ledger for broad idea runs. "Representative testing" is not the same thing as exhaustive coverage.
- Separate generation from evaluation. A loop that keeps replaying the current trader can look busy while learning nothing.
- Cache hits are not new evidence. When an experiment deduplicates, write a different hypothesis instead of celebrating the old result again.
- Record negative results. They stop the same weak idea from being rediscovered under a new label.

## Candidate Quality

- A local replay winner is not automatically a live candidate. Check product attribution, drawdown, final inventory, fill assumptions, and official-run translation.
- Rank candidates by robust evidence, not just headline PnL. A smaller PnL gain with lower drawdown, fewer orders, and cleaner fills can be the better candidate.
- Ties need a rule. Prefer the smaller, simpler, safer candidate unless there is concrete evidence for the more complex one.
- Product sleeves should be judged separately. Aggregate PnL can hide a product that is losing money or carrying stale inventory.
- A tiny low-fill edge needs official fill proof before it deserves live risk.

## Replay And Market Mechanics

- Replay assumptions matter as much as alpha math. Same-tick trade visibility, passive queue share, hidden fills, and truncated official horizons can all change the story.
- For IMC-style order books, always check aggregate order exposure after composing multiple sleeves. The exchange cancels orders if the combined worst case breaches limits.
- Passive fills need denominator evidence. "It filled in local q-share replay" is not enough by itself.
- Official short-horizon runs and full live horizons answer different questions. Do not let one silently stand in for the other.
- Logs can carry different truths. JSON summaries, sidecar source files, and text logs each reveal different parts of a run.

## Agentic Workflow

- Subagents are useful when they own one bounded question: code impact, risk, replay assumptions, history, or verification.
- The main thread should keep the final judgment. Subagents gather evidence; they do not decide the release.
- Agent-authored code variants should be self-contained. Local wrapper imports are easy to miss and fail in restricted upload environments.
- Unified diffs are brittle. For generated algorithm experiments, full source variants are often safer than fragile hunks.
- Long-running MCP calls should detach or write artifacts. After a timeout, inspect the session manifest before retrying.

## Tooling

- Durable sessions are worth the overhead. They make it possible to recover from timeouts, crashes, stale status, and noisy experiments.
- Compact polling should stay compact. Large replay rows belong in artifacts, not status responses.
- Public release docs should summarize artifacts, not ship the whole scratch tree.
- `.gitignore` should exclude generated candidates, replay outputs, official logs, caches, and large round data.
- Upload preflight should scan for local paths, dynamic generated imports, debug prints, and file size before any final submission.

## Code Style

- Comments should explain intent, risk, and tradeoffs. They should not narrate obvious syntax.
- Keep the live trader self-contained. Research infrastructure can be rich; uploaded strategy code should be portable.
- Use internal caps as the risk switchboard and final validation as the last line of defense.
- Persist only compact state in `traderData`; assume globals may disappear between calls.
- When behavior changes, compile, run focused tests, and record the verification result before calling the task done.
