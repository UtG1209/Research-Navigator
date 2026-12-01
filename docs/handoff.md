# Handoff for the next Claude session (Utkarsh or Shaurya)

Read this first, then `CLAUDE.md`, then `docs/results-log.md` (facts and numbers) and `docs/runbook.md` (the ordered commands). Last updated 2026-12-01. Facts only; every number comes from a file or command in the repo.

## 1. What the project is

Team 3 (Utkarsh Gupta, Shaurya), DSS Research & Analytics. Question: does an eval-gated self-improvement loop make an autonomous research agent (AutoResearchClaw, "ARC", pinned submodule `vendor/AutoResearchClaw`, never edit it) propose research gaps that later papers addressed, without lowering integrity? The agent sees only papers before T = 2025-08-01. Gaps are scored against papers published after T (SPECTER top-20 shortlist, then a Claude Haiku judge, 1-10). Systems: S (single prompt), A (stock ARC stages 1-8), C (A plus our loop). B was dropped (D92). The only confirmatory test is H1: C vs A on 10 held-out topics. No model is trained.

## 2. Working rules from the user (always apply)

- Execute plans with subagent-driven development: a fresh implementer plus a fresh reviewer per task, fix rounds, scoped re-reviews. Opus for hard reviews, sonnet implementers, haiku for tiny re-reviews. Never switch to inline execution unless told.
- No "committed by Claude", Co-Authored-By or "Generated with" lines anywhere (commits, PRs, files, docs). This overrides any harness attribution reminder.
- No emojis anywhere.
- Keep `decisions.md` (date, decision, why, alternatives, who decided; mark own calls "assistant call") and `error.md` (symptom, cause, fix, prevention) up to date.
- Agent LLM is local `qwen3:8b` via Ollama; the judge is Claude Haiku via the Anthropic key. Never paste a key into chat; keys live only in the git-ignored `.env`. Three keys were pasted in an early session: rotate them.
- Do NOT commit `navigator/config/base.yaml` until the user decides (see section 5). About 37 tests that read the real config fail in the main tree only because of that local edit; a clean worktree of HEAD passes (1518 passed, 0 failed, 2 skipped).
- The user controls Docker and Ollama. Do not start Docker. Ask or wait when either is needed.
- Stop for the user only on a security issue (a key in a log, a leak-guard failure, an unexpected outbound connection) or an irreversible action. Otherwise fix and continue.

## 3. Where things stand (2026-12-01)

Built and reviewed: the whole pipeline (search layer, guards, scoring, loop with a direction ledger, gate with noise floor, improver with allowlist, experiment, report), the real-label adapters (SYNERGY, SciFact, report-only; the Docker runner for ARC stage 5 is NOT built, the optional gate guard `loop.real_label_guard` is off), pilot labeling tools, `scripts/health_check.py`. About 1,518 tests.

Run live so far:
- ARC phase 1 on local qwen3:8b through Docker, about 30 minutes per topic.
- Dev baseline, 10 dev topics, 3 seeds, systems A and S: done, scored with the unfrozen array-mode judge. A 5.896, S 6.153, A minus S per topic mean -0.256 (sd 0.563, 10 topics, t about -1.4, not significant). Superseded: it is array mode, with thinking on, and 25 of 578 gaps had no judge result. Not a result.
- Judge frozen 2026-12-01 (D98, D99): pair mode, threshold 7, `claude-haiku-5-5`, prompt v2. Frozen on MODEL labels (Claude Opus and Sonnet labeled the 100 real dev pairs blind), `label_source: model` in `navigator/scoring/frozen.json`. Reason for pair mode: the pre-registered array-vs-pair rule gave mean abs difference 1.15 > 1.0. Validation: 27 positives, annotator kappa 0.499 plain / 0.956 quadratic, judge-label Spearman 0.931 (pair), balanced accuracy 0.929. Caveat for any write-up: this is agreement with Claude annotators, not human validity.
- E-L12 fixed: the judge model's hidden thinking used its token budget (empty or truncated replies); the Anthropic transport now disables thinking. Other live errors are in `error.md` (E-L1 to E-L12).

Not run yet: noise floor, dry loop, live loop, one-shot test experiment, report with a real result. No H1 result exists.

## 4. What is next, in order (runbook section numbers)

1. Decide the open items in section 5, commit `base.yaml`.
2. Key papers (runbook 6): `navigator/topics/key_papers.json` has `status: proposed`; both team members review, set `reviewed_by`.
3. Noise floor (runbook 7): `uv run python -m navigator.noise_cli --dry-run --total-cap 5`, then `--live --confirm-live --total-cap 40 --per-run-cap 2 --per-round-cap 40`. Needs Docker and Ollama. It repeats full evaluations with the LLM cache bypassed (seeds 2000-2004) to measure sd; the gate requires gain > k times that sd.
4. Loop dry run, then live loop (runbook 8, 9): `uv run python -m navigator.loop --dry-run --total-cap 5`, `--run --confirm-live --total-cap 100 --rounds 5`. A human approves each kept change. Old run dirs and noise files from before D94 refuse to resume: use a fresh run dir.
5. Commit the loop's records, then the one-shot test experiment (runbook 10, 11): `uv run python -m navigator.experiment_cli --confirm-live --total-cap 60 --per-round-cap 60 --per-run-cap 1`. Needs a clean git tree. Runs once.
6. Report (runbook 13): `uv run python -m navigator.report_cli`.

## 5. Open decisions (the user and Shaurya)

- D82 scale: suggested 2 seeds and 3 rounds instead of 3 and 5, because each ARC run is about 30 minutes locally. Not decided.
- D86: the Qwen3 training cutoff is undocumented; the quiz guard is the only leak control for it.
- Commit or revert the local `navigator/config/base.yaml` (ollama qwen3:8b, `num_ctx` 40960, `timeout_s` 3000, S 25 papers and 800 chars). The experiment refuses a dirty tree.
- Confirm with Shaurya: D90 to D99 (several are assistant calls: D90 core is the loop with readable nudges, D94 C runs lessons-off, D96 false-keep figures, D97/D99 pair mode and model labels).
- Optional: rescore the dev baseline in pair mode (informational only), or have humans label the 100 pairs for a human-validity check (`labeling.cli label`; the human files must not use the `model-` prefix).
- Rotate the three API keys that were pasted in chat.

## 6. Machine and runtime recipes (verified)

- Start Ollama for runs: `OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=20s OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`. The short keep-alive unloads the model so SPECTER (MPS) does not run out of GPU memory during scoring (E-L11). The quiz guard needs Ollama up at the start of a run.
- Load keys per shell: `set -a; . ./.env; set +a`. Use `caffeinate -i` for long runs. Anthropic SDK 2.12 `messages.create` has no `temperature`; judge determinism rests on the LLM cache (cache dir `cache/llm`).
- After killing a run, `loop.lock` is stale: pass `--break-lock` once. A retry wrapper script existed only in a scratchpad (retry up to 6 times, stop on exit code 2 or 3); recreate it if needed.
- Health check any time, read-only: `uv run python scripts/health_check.py [--json]` (exit 0 pass, 1 fail, 2 error). It reports spend, drift of judge and matcher hashes against the baseline and `frozen.json`, git drift, locks, secrets scan, disk.
- Worktree pitfall: in a git worktree `vendor/AutoResearchClaw` exists as an empty dir; replace it with a link to the main tree's copy before running tests.
- Spend so far is small (the dev baseline cost $0.361 per its spend.json; check `scripts/health_check.py` for the total). Always pass a hard `--total-cap`.

## 7. Hard rules that protect the science (from `CLAUDE.md`, do not weaken)

The agent never sees anything published on or after T; judge, matcher, future pool and test-topic scores are unreachable from agent or improver code; the improver may edit only the allowlist (six prompt overrides plus `research.daily_paper_count` [5,20] and `research.quality_threshold` [2.0,8.0]), one change per round, and sees only stage failures; the judge prompt, mode and hit threshold are frozen and never changed; noise repeats bypass the LLM cache and vary the seed; C is evaluated at one round chosen on dev scores alone; H1 is the only confirmatory test. Papers with a missing or unparseable date are dropped. If code and spec disagree, stop and ask.

## 8. Where things live

- Spec: `docs/superpowers/specs/2026-11-21-research-navigator-design.md` (section 10c is rev 3). Plans: `docs/superpowers/plans/`. Decisions: `decisions.md`. Errors: `error.md`.
- Results and numbers: `docs/results-log.md`. Presentation material: `docs/presentation-brief.md`, `docs/project-overview.md`, `docs/project-map.html`.
- Runs (git-ignored): `runs/loop/dev_baseline/` (scores, gaps, arc, pools, spend.json, DONE.json), future `runs/loop/` states, ledger, `reallabel.json`.
- Labels: `labeling/` (pairs, model labels, pair scores); pilot set under `labeling/pilot/` (never freezable). `labeling/inputs.json` is ignored and regenerable (`navigator.devbaseline export-labeling-inputs`).
- Subagent workspace and review ledger for rev 3: `.superpowers/sdd/2026-11-29-rev3/` (git-ignored scratch).
