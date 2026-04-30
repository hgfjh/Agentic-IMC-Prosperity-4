# Public Release Prep

## Checklist

- [x] Review project workflow and existing release-prep notes
- [x] Decide subagent strategy before substantive work
- [x] Spawn public-release, code-comment, and README/verification scouts
- [x] Replace raw task history with public-facing release notes
- [x] Replace raw lessons ledger with curated lessons learned
- [x] Write portfolio README with empty IMC Prosperity 4 placement placeholder
- [x] Replace architecture notes with project-specific architecture overview
- [x] Add `.gitignore` for generated artifacts, caches, logs, and large round data
- [x] Polish comments in `algorithm.py` and the prosperityResearch MCP server
- [x] Run compile, focused tests, leak scans, and upload preflight
- [x] Record final verification results

## Scope

Goal: prepare the project for a public GitHub release as a portfolio piece.

Public narrative: this repo is primarily about research infrastructure, not only final contest rank. The interesting work is the durable MCP-backed workflow for generating, replaying, scoring, and learning from candidate trading ideas.

Files in release-prep scope:

- `README.md`
- `algorithm.py`
- `scripts/prosperity_research_mcp_server.py`
- `.agents/skills/prosperity-research-session/SKILL.md`
- `AGENTS.md`
- `ARCHITECTURE.md`
- `tasks/lessons.md`
- `tasks/todo.md`
- `.gitignore`

## Subagent Notes

Subagents were used because the task spans docs, code readability, release hygiene, and verification.

- Public-release scout: identified missing README, raw task-log path leaks, large artifact risk, missing ignore rules, and need for a real architecture doc.
- Code/comment scout: found `algorithm.py` already well commented and recommended focused comment polish; flagged MCP wrapper and service/session-store surfaces as the highest-value docstring targets.
- README/verification scout: recommended the portfolio narrative, placement placeholder, release hygiene scans, compile checks, focused tests, and upload preflight.

## Verification

Completed commands:

```powershell
python -m py_compile algorithm.py scripts\prosperity_research_mcp_server.py scripts\prosperity_research_cli.py prosperity_research\service.py prosperity_research\contracts.py prosperity_research\session_store.py
python -B -m pytest -q -p no:cacheprovider tests\test_algorithm_taker_probe.py tests\test_candidate_preflight.py tests\test_round4_replay.py tests\prosperity_research\test_research_loop_hardening.py
python scripts\preflight_candidates.py --paths algorithm.py --roots --output tasks\generated\public_release_preflight_algorithm.json --require-official-upload-safe
# Run a release hygiene scan for local absolute paths, usernames, credentials, and private-key text.
```

## Review

- `README.md` now frames the project as research infrastructure and includes `Final IMC Prosperity 4 placement: ____`.
- `ARCHITECTURE.md` now explains the trader, research service, MCP server, repo-local skill, artifacts, and verification layers.
- `AGENTS.md`, `tasks/lessons.md`, and `tasks/todo.md` are curated public-facing docs instead of raw internal logs.
- `.gitignore` excludes caches, generated artifacts, official logs, round CSVs, and local editor/agent state.
- `algorithm.py` comments were polished without changing runtime behavior.
- `scripts/prosperity_research_mcp_server.py`, `prosperity_research/service.py`, `prosperity_research/contracts.py`, and `prosperity_research/session_store.py` now have clearer purpose comments/docstrings.
- `.vscode`/`.codex` MCP config docs no longer expose a local user path.
- Compile passed.
- Focused tests passed: `160 passed`.
- Upload preflight passed: `candidate_count=1`, `pass_count=1`, `fail_count=0`.
- Release scans found no local absolute path/user-name hits, no key/credential hits, and no generated-import/print hits in `algorithm.py`.
- Later update: the folder is now a git repository for publication.
- License update: MIT license added for GitHub publication.

# GitHub Publication

## Checklist

- [x] Inspect git status, branch, remote, and GitHub CLI availability
- [x] Delegate release-hygiene and GitHub-publish scouting
- [x] Add MIT `LICENSE`
- [x] Stage curated public-release files
- [x] Commit release snapshot
- [x] Rename local branch to `main`
- [x] Confirm GitHub authentication
- [x] Create public GitHub repository `Agentic-IMC-Prosperity-4`
- [x] Push local branch to GitHub

## Notes

- Local repo status at start: fresh git repository, no commits, branch `master`, no remote.
- Local commit created: `Prepare public release`.
- Local branch renamed to `main`.
- Validation before commit: compile passed; focused pytest passed with `160 passed`; upload preflight passed.
- Requested repository title/name: `Agentic IMC Prosperity 4`. GitHub repo names normally use a URL-safe slug, so use `Agentic-IMC-Prosperity-4` and set description/title text to the requested phrase.
- `gh --version` passed.
- `gh auth status` failed: active account token is invalid. Need GitHub CLI re-auth before remote create/push can complete.
- Re-auth confirmed through Windows keyring.
- Public repository created and pushed: `https://github.com/hgfjh/Agentic-IMC-Prosperity-4`
- Local `main` tracks `origin/main`.
