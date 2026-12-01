# Research Navigator: overview, guardrails and how to present it

Status as of 2026-12-01. Items marked PROPOSAL are not decided and not built.

## 1. The core idea

A research agent (AutoResearchClaw, ARC) proposes research gaps. We let it improve itself, but only by editing its own prompts and two bounded settings, one change per round, and a change is kept only if it beats measured noise on dev topics, passes a regression suite and a human approves. We then test the frozen result once on held-out topics. No model is trained and no weights are edited.

Question: does an eval-gated self-improvement loop make the agent propose gaps that later papers actually addressed, without lowering the integrity of what it writes?

## 2. Systems compared

- S: a single LLM prompt over the retrieved papers.
- A: stock ARC (stages 1-8).
- B: dropped (D92). ARC writes no lessons in phase 1 (measured, D83), so B equals A.
- C: A plus our improvement loop.
- Confirmatory test: C vs A on the 10 held-out topics (H1). H2 (paper integrity) and H3 (exploratory comparisons) are not confirmatory.

## 3. The pipeline, step by step

1. Topic list: 25 ML areas, split 10 dev / 10 held-out test / 5 dry-run, frozen.
2. Search: the agent sees only papers published before T = 2025-08-01 (date-filtered search proxy).
3. Systems S, A, C produce ranked top-10 gaps per topic, 3 seeds.
4. Future pool: for each topic, papers published after T, built once, shared by all systems.
5. Matcher (SPECTER): the 20 closest later papers per gap.
6. Judge (Claude Haiku, a different provider from the agent): scores each gap-paper match 1-10.
7. Statistics: per-topic mean over seeds, bootstrap CI over topics, C minus A.
8. Loop: trace dev runs, per-stage evals, failures become regression tests, the improver proposes one prompt change, the gate keeps or drops it, a human approves, 5 rounds maximum.
9. Freeze: the round with the best dev score is frozen before any test run.
10. One-shot test experiment on the held-out topics, then the report.
11. Phase 2 (built as checkers, runner deferred): full 23-stage runs and an integrity check of citations and numbers (H2).

## 4. Guardrails built so far

### No leakage of the future into the agent
- Date filter on every search source, re-checked after retrieval; papers with a missing, year-only or unparseable date are dropped and logged.
- Cutoff guard that can only move earlier; an environment flag marks agent-side code.
- ARC runs in Docker with an internal network. Its only route out is our proxy (search only, date-filtered). It holds no real LLM keys: the model and keys live in a host-side shim.
- Every stage-4 candidate paper must have come through the proxy. Invented or placeholder papers stop the run (this caught real failures twice).
- Search guard (known later papers must not be findable; pre-cutoff controls must be found) and quiz guard (the model must fail a quiz about post-cutoff findings). Both must pass before any run and fail closed on any source error.
- Config loader refuses: same provider for agent and judge, a model cutoff less than 3 months before T, a scoring date less than 12 months after T. An undocumented model cutoff (Qwen3) is a loud warning; the quiz guard is then the only control.
- Per-run snapshots of lessons and caches, so no run reads another topic's output.

### The improver cannot cheat
- It sees stage-level failures and trace text only: never judge scores, judge rationale, per-gap scores or any test-topic information.
- Allowlist: six prompt override files plus two bounded config keys (daily_paper_count 5-20, quality_threshold 2.0-8.0). Anything else is rejected.
- One change per round: one path, one hunk, 20 KiB maximum. The evaluation runs main-branch code with the copy's data only, so no improver code ever executes.
- Read-only to it: scoring, guards, loop, topics, integrity, the judge prompt, the threshold file.

### The keep/drop gate
- Gain must exceed k times measured noise (k at least 2) plus a tiny epsilon; non-finite numbers fail closed.
- Noise is the standard deviation of one full evaluation, measured from repeats that bypass the LLM cache and vary the seed.
- Every regression test must pass; a human approves; vetoes are logged and count as part of system C.
- Budget stops are resumable; protocol files hash everything that matters scientifically.

### Overfitting and the held-out test
- The loop never computes or reads test-topic scores (a deliberate design choice, D48).
- The frozen round is chosen by dev score alone, before any test run.
- The test experiment is one-shot: clean git tree, recorded HEAD and source hashes, a fixed-path attempts log, a completion marker. A rerun cannot be hidden.
- Only the experiment and report code may touch the test split.

### Measurement validity
- The judge is frozen after hand-labeling: prompt, code, mode, threshold and model are hashed. Rules: Cohen's kappa at least 0.6, at least 10 positives, judge-vs-human Spearman at least 0.5.
- Judge prompts are tag-wrapped with angle brackets stripped (prompt-injection hardening).
- One shared, system-independent future pool per topic; topics with fewer than 20 pool papers are excluded and listed.
- Null baselines (gaps from another topic, a gap that restates the topic name) are scored the same way.
- Statistics: topic is the unit, seeds are averaged within topic, bootstrap CI, permutation test, Wilcoxon for 6 or more topics. Only H1 is confirmatory; no multiplicity claim.

### Operational safety
- Spend caps enforced in code; dry run before any real run.
- Local-model guards: a prompt that would overflow the context fails closed instead of being silently truncated; an LLM call count of zero for a stage fails the run (this caught ARC running with no model attached); Ollama failures fail the stage.
- Search quorum: a run that loses half its queries aborts with a clear message; degraded retrieval and non-default sources are flagged in the results.
- Secrets live in a git-ignored .env; API keys are redacted from every log and error, and the OpenAlex key reaches only the proxy container.
- Process: every task was built by one subagent and reviewed by a fresh one (about 29 tasks, with fix rounds); decisions.md and error.md record choices and failures; about 1,380 automated tests.

## 5. What the live runs have shown so far

- ARC phase 1 runs end to end on a local 8B model for free, about 30 minutes per topic on a quiet laptop.
- Seven real failures were found and fixed only because we ran it for real (image build, no model attached, context overflow, invented candidates, search rate limits, Docker lookup, memory-pressure timeout). Each is in error.md.
- Run for real: system S, the matcher, the judge and the dev baseline (A 5.896, S 6.153, unfrozen array judge, superseded). The judge is now frozen in pair mode, threshold 7, on model labels (Opus and Sonnet), a weaker validation than human labels (D98, D99). Also found and fixed: the judge's hidden thinking ate its token budget (E-L12).
- Not yet run for real: the noise floor, the loop, the test experiment.

## 6. PROPOSAL: real labels as a second evaluation track

Real labeled data makes the loop less dependent on one AI judge.
- SYNERGY (26 systematic reviews, 169,288 records, CC0) gives real include/exclude labels. ARC's stage 5 is a literature screen, so screening recall and precision can be measured directly against it.
- SciFact (1,409 claims) gives real labels for whether a cited abstract supports a claim. It can serve as a cheap integrity measure for ARC's extracted claims.
- Use them as stage-level evals and as secondary "do not get worse" metrics in the gate, next to the gap score. The 100 hand-labeled pairs remain the judge validation.
- Caveats: SYNERGY is mostly medical and not time-split (the model may have seen those reviews); stage 5 prompts are about 25K tokens and the local model is slow, so use samples; adapters are needed for both datasets.

## 7. PROPOSAL: framing the improvement as readable direction nudges

Each round the improver proposes one readable edit that moves the agent in a named direction (for example "state which prior paper a gap is not already covered by", "prefer specific over broad gaps"). Because the edit is a prompt diff, every change is interpretable by construction, and a direction ledger (direction, diff, dev gain, kept or dropped) shows which nudges help.

## 8. How to present it

Suggested 10-12 minute talk:
1. The problem: autonomous research agents are hard to evaluate honestly (leakage, noise, overfitting).
2. The idea: a self-improving agent edited only through readable prompt diffs, gated by measured noise.
3. The design: the pipeline diagram (section 3).
4. The guardrail wall: one slide per group in section 4, with the single most convincing example each.
5. What went wrong when we ran it (section 5): the seven real failures, including the guard that stopped invented papers. This is the strongest evidence of rigor.
6. The result slot: C vs A with CI, or an honest "no clear difference" with the minimum detectable effect.
7. Limits: small model, 10 test topics, lower-bound metric.
8. Real-label track: SYNERGY and SciFact adapters, screening metrics and an optional gate guard (`loop.real_label_guard`, off) are built; the Docker runner that feeds records through ARC stage 5 is pending. The report prints a real-label section from `reallabel.json`.
9. Next: phase 2 integrity.
Formats: a one-page architecture diagram, a guardrail table slide, a short live demo of a guard firing, and a failure gallery.
