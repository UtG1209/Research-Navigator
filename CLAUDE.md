# Research Navigator

Team 3 (Shaurya, Utkarsh Gupta), DSS Research & Analytics. A pilot study: does an eval-gated self-improvement loop make an autonomous research agent (AutoResearchClaw, "ARC") propose research gaps that later papers actually addressed, without lowering the integrity of the papers it writes?

No model is trained or fine-tuned. The agent changes only its own prompts and settings between runs.

## Source of truth

- Start here in a new session: `docs/handoff.md` (current state, next steps, open decisions).
- Design: `docs/superpowers/specs/2026-11-21-research-navigator-design.md` (includes rev 2)
- Plan: `docs/superpowers/plans/2026-11-21-research-navigator.md` (18 tasks)
- Decisions: `decisions.md`. Errors and fixes: `error.md`.
- If code and the spec disagree, stop and ask. Do not silently change the design.

## Working rules (from the user, always apply)

- Execute plans with subagent-driven development (a fresh implementer plus a fresh reviewer per task). Never switch to inline execution without being told.
- Do not add any "committed by Claude", "Co-Authored-By: Claude" or "Generated with Claude Code" line to commits, pull requests, files or docs.
- No emojis anywhere: code, comments, docs, commit messages, output.
- Every non-trivial decision goes into `decisions.md` (date, decision, why, alternatives, who decided). Mark my own calls as "assistant call" until the team confirms.
- Every error that took more than a few minutes, or that could recur, goes into `error.md` (symptom, cause, fix, how to prevent).
- Do not build before the plan task says so. Do not skip a task's failing-test step.

## Architecture in one paragraph

ARC is a pinned submodule at `vendor/AutoResearchClaw`, run in a container. Our package `navigator/` wraps it: a date-filtered cached search layer, tracing, scoring (matcher, judge, stats), leak guards, stage evals, a regression suite, an improver and a keep/drop gate. Systems compared: S (single LLM prompt), A (stock ARC), C (A plus our loop; B, ARC with its own lessons, was dropped because it equals A in phase 1, D92). Phase 1 runs ARC stages 1-8 (gap-finding). Phase 2 runs stages 1-23 with an integrity check.

## Models and providers

- Agent LLM: local `qwen3:8b` through Ollama (see `navigator/config/base.yaml`; the committed base.yaml may still say Groq until the local edit is committed, see docs/handoff.md). Open-source model with an old training cutoff.
- Judge LLM: Claude Haiku via the Anthropic key (default `claude-haiku-5-5`, to be verified). Must stay a different provider from the agent.
- Config lives in `navigator/config/base.yaml`. The loader rejects same-provider setups, a model cutoff less than 3 months before T, and a scoring date less than 12 months after T.

## Hard rules that protect the science

1. The agent never sees anything published on or after T. All agent-side search goes through `PastSearch`. ARC runs with no network except the search proxy and LLM endpoints.
2. `FuturePool`, the judge, the matcher, test-topic scores and `runs/overfit.jsonl` are never reachable from agent or improver code.
3. The improver may edit only the allowlist: ARC prompt overrides and C's config values for stages 1-8. It sees stage-level failures and trace text only, never judge scores or rationale.
4. These are read-only to the improver: `navigator/scoring/`, `guards/`, `loop/`, `topics/`, `integrity/`, the judge prompt, `threshold.json`, `runs/overfit.jsonl`.
5. ARC lessons and caches are isolated per (system, topic, seed). C starts from the frozen dev-only lessons store; A has lessons off.
6. The hit threshold, judge prompt and judge mode are frozen after hand-labeling (Task 12) and never changed.
7. Noise repeats must bypass the LLM cache and vary the seed.
8. C is evaluated at one round chosen by dev score alone, frozen before any test run.
9. H1 (C vs A on held-out topics) is the only confirmatory test. H2 and H3 are exploratory.
10. Papers with a missing, year-only or unparseable date are dropped and logged.

## Layout

```
vendor/AutoResearchClaw/   pinned ARC submodule
navigator/                 our package (config, search, systems, scoring, guards, labeling, loop incl. the direction ledger, integrity, isolation)
navigator/reallabel/       real-label track: SYNERGY and SciFact adapters, screening metrics
tests/                     pytest, mirrors navigator/
docs/superpowers/          specs and plans
docs/arc-hooks.md          verified ARC patch points (Task 1)
docs/cost-estimate.md      token and USD estimate (Task 1)
decisions.md, error.md     project logs
runs/                      immutable run outputs (git-ignored)
```

## Commands

Filled in as tasks land. Planned:

- Install: `uv sync`
- Tests: `uv run pytest -v`
- One test: `uv run pytest tests/test_x.py::test_name -v`
- Lessons store, dev baseline, labeling inputs (before labeling; dry run by default): `uv run python -m navigator.devbaseline build-lessons|run-baseline|export-labeling-inputs` (docs/runbook.md step 4)
- Test-topic experiment (once, after the loop is frozen): `uv run python -m navigator.experiment_cli --confirm-live --total-cap <usd>`
- Results report (reads files only, after the experiment's DONE.json): `uv run python -m navigator.report_cli` (writes `runs/loop/report.md`; exit 2 if blocked). Real-run order: `docs/runbook.md`

Secrets (`GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `OPENALEX_API_KEY`) live in `.env`, which is git-ignored. Never commit them.

## Conventions

- Python 3.12+, type hints on public functions, pydantic for config and shared types in `navigator/types.py`.
- Tests first: write the failing test, run it, implement, run it again, then commit. Fakes are injected through protocols; assert call counts on fakes so tests cannot pass trivially.
- Small commits, one task per commit, message style `feat: ...`, `fix: ...`, `chore: ...`, `test: ...`. No attribution lines.
- Spend caps are enforced in code (`BudgetExceeded`). Dry run before any real run.

## References (inspiration, not dependencies)

- AutoResearchClaw (MIT): the base pipeline.
- paper-orchestra (Apache-2): autorater and literature-agent patterns for the matcher and judge.
- self-improving-agents-talk (no license): loop pattern only. Do not copy its code.
