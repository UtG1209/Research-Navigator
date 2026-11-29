# Research Navigator: Design

Date: 2026-11-21. Team 3 (Shaurya, Utkarsh Gupta). Source: Revised Proposal (13 Nov 2026) and talking points.
Items marked **[call]** are my decisions, not agreed with the team. Items marked **[verify]** are assumptions about AutoResearchClaw (ARC) internals to confirm in the first week.

## 1. Intent

Test whether an eval-gated self-improvement loop makes an autonomous research agent (ARC) propose research gaps that later papers actually addressed, without lowering the integrity of the papers it writes. A "good gap" is measured by a time-split check: the agent reads only papers before cutoff T, and each gap is scored against papers published after T.

This is a pilot for a data science society. The deliverable is a reproducible harness and a measured, honestly reported result, not a product.

## 2. Goals, non-goals, anti-goals

**Goals**
- Run four systems under identical conditions: S (single LLM prompt), A (stock ARC), B (ARC + its built-in cross-run lessons), C (B + our loop).
- Phase 1: gap-finding only (ARC stages 1-8), ending in a ranked top 10 gaps per topic. Phase 2: full runs (stages 1-23) for A and C, plus an integrity check.
- A self-improvement loop: trace, evaluate, regression-test, propose one change, keep or drop under a pre-set rule.
- Everything needed to defend the result: noise floor, held-out topics, leak checks, judge validation against hand labels.

**Non-goals**
- No model training or fine-tuning of any kind.
- No new research pipeline of our own. ARC is the pipeline.
- No domains beyond the 25 ML topics of ARC-Bench.
- No web UI. CLI and files only. **[call]**
- No claim that the match score equals research quality. It is a lower bound.

**Anti-goals (failure even if it runs)**
- Any leak of post-T information into the agent (search, model knowledge, topic text).
- The improver able to edit its own grader, judge, logs or the held-out topics.
- Keeping a change that only beat noise by luck.
- Condition A not being genuinely stock ARC.

## 3. Constraints

- T is at least 12 months before the scoring date. Agent LLM training cutoff is at least 3 months before T. So the agent LLM is an older model. Judge LLM is from a different provider than the agent's.
- Topic input to the agent is the area name only (ARC-Bench's detailed questions postdate T).
- Same LLM, topics, cutoff, search tools, per-run budget and judge for every system at test time.
- 25 topics split 10 dev / 10 held-out test / 5 dry-run. The improver never sees test topics or their scores.
- Max 5 improvement rounds. Spend caps per run and per round, set up front.
- ARC runs inside an isolated container with limited keys (it executes generated code) and no network except through our `PastSearch` proxy and the LLM endpoints. **[rev 2]**
- ARC's cross-run lessons and every ARC cache are isolated per (system, topic, seed): each run starts from a snapshot. B and C start from a frozen dev-only lessons store; A starts with lessons off. No run can read lessons written on another run's topic. **[rev 2]**
- 3 seeds per topic; scores are averaged within topic before any comparison. **[rev 2]**
- Statistically, H1 is the only confirmatory test. H2 and H3 are exploratory. No multiplicity correction is claimed. **[rev 2]**
- C is evaluated at one round chosen by dev score alone (never by test score), frozen before any test run. **[rev 2]**
- Phase 1 done by mid-February 2027, phase 2 by March 2027.

## 4. Approaches considered

1. **Pin ARC, add our own package beside it. Chosen.** ARC is a pinned submodule with a minimal patch for date-filtered search. All our code lives in `navigator/`. Stock A stays credible; upstream drift is the cost.
2. Fork ARC and edit in place. Easiest hooks, but A stops being clearly stock and upstream merges hurt.
3. Write our own 8- or 23-stage pipeline. Full control, but contradicts the proposal and costs weeks before any science runs.

The team chose "full system on top of ARC", which is approach 1 at full scope.

## 5. Architecture

```
Research Navigator/
  vendor/AutoResearchClaw/        pinned submodule (MIT), minimal date-filter patch only
  navigator/
    config/                       one YAML per system (S, A, B, C), shared base config
    topics/                       25 ARC-Bench ML topics + dev/test/dry split (frozen file)
    search/                       time-split search layer + on-disk cache (arXiv, Semantic Scholar, OpenAlex)
    systems/
      single_prompt.py            S: one LLM call over the cached papers -> 10 gaps
      arc_runner.py               A/B/C: runs ARC stages 1-8 (phase 1) or 1-23 (phase 2)
    scoring/
      matcher.py                  top-20 later papers per gap (scientific-paper embedding search)
      judge.py                    cross-provider LLM judge, 1-10 alignment
      metrics.py                  mean match score, hit rate, false-gap rate, specificity
      stats.py                    topic-level bootstrap, Wilcoxon signed-rank, effect sizes
    guards/
      leak_search.py              known-later-paper queries must return nothing
      leak_quiz.py                20-question quiz on post-T findings; model must fail
    labeling/                     tool + files for 100 hand-labeled gap-paper pairs, Cohen's kappa
    integrity/                    phase 2: citation existence/support, numbers-in-result-files
    loop/
      trace.py                    per-stage trace (inputs, outputs, tool calls, cost)
      evals.py                    per-stage evals (screening kept key papers, false gaps, citations real)
      regress.py                  failures become regression tests; suite runner
      improver.py                 proposes ONE change as a draft diff; writes only to the editable surface
      gate.py                     keep/drop rule (section 7)
      noise.py                    noise floor from repeats of the unchanged agent
    runs/                         immutable run outputs, keyed by system/topic/seed/round
  tests/
  docs/superpowers/specs/
```

### Data flow (phase 1)
topic name -> time-split search (<T, cached) -> system S/A/B/C -> ranked top-10 gaps -> matcher (>T papers) -> judge -> per-gap score -> per-topic mean -> stats across topics.

### Time-split search
All systems read from one cache keyed by (query, source, T). Every source call is filtered to publication date < T, and results are checked again after retrieval (date field present and < T; papers with missing dates are dropped and logged). ARC's literature stage is pointed at this layer **[verify: ARC's literature module accepts an injected search backend or can be patched in one place]**.

### Editable surface (what the improver may change)
Only ARC prompts/skills/settings for stages 1-8: `prompts.default.yaml` overrides and config values in the C system's YAML. Read-only to the improver: `scoring/`, `guards/`, `loop/`, `topics/`, `integrity/`, the judge prompt, the logging code. Enforced by file permissions in the improver's working copy and a diff check in `gate.py` that rejects any change outside the allowlist.

## 6. Evaluation

- **Main score:** per gap, the max judge alignment (1-10) over the 20 most similar post-T papers; mean over 10 gaps per topic and over topics. Matching model: SPECTER v1, sentence-transformers/allenai-specter at a pinned revision (originally SPECTER2; that needs the `adapters` package, see D34) (title + [SEP] + abstract) **[call]**. Judge: different provider from the agent.
- **Future pool [rev 2]:** per topic, built once from a fixed query set (topic name plus its 10 most frequent pre-T key terms), all three sources, window T to scoring date, capped at 500 papers by relevance. Pool size is reported per topic; a topic with fewer than 20 pool papers is excluded and listed.
- **Judge protocol [rev 2]:** one call scores all 20 candidates in a shuffled order. Before use, per-array scores are checked against per-pair scores on the labeled set; if they differ materially, switch to per-pair calls.
- **Null baselines [rev 2]:** scored with the same pipeline: (a) gaps from a different topic, (b) a gap that restates the topic name. Reported next to every system to calibrate the score.
- **Labeled pairs [rev 2]:** 100 dev-topic pairs sampled from S, A and B outputs, stratified by judge score; report the number of positives. The hit threshold is fit on these and frozen.
- **Secondary:** hit rate (threshold fixed once from the 100 hand labels, never changed), false-gap rate (gap already addressed before T), specificity (vague gaps matching everything).
- **Judge validation:** before any test run, both team members label the same 100 gap-paper pairs independently; report judge-vs-human agreement and Cohen's kappa between us.
- **Statistics:** topic is the unit. Bootstrap over topics for the 95% CI of C minus A; Wilcoxon signed-rank within topics. H1 holds if the CI is above zero. Report effect sizes; do not overclaim with 10 topics.
- **H2 (phase 2):** integrity failure rate (non-existent or unsupporting citation; number not in result files) for A vs C.
- **H3 (exploratory):** C vs B, and A vs S.
- **Leak checks run before every test run:** search guard and quiz guard. Failing either blocks the run.

## 7. Self-improvement loop

Per round: trace dev runs -> evaluate each stage -> add failures to the regression suite -> improver reads traces and failures, proposes one change as a draft diff -> gate.

A change is kept only if all four hold:
1. Dev mean match score rises by more than 2 times the standard error of the dev mean, estimated from at least 3 repeats of the unchanged agent that bypass the LLM cache and vary the seed. **[rev 2, replaces the max-difference rule]**
2. No secondary metric (false-gap rate, specificity) gets worse beyond noise.
3. Every regression test passes.
4. A human approves. Approve or veto only; vetoes are logged and count as part of system C.

The improver sees stage-level failures and trace text only. It never sees judge scores, judge rationale, per-gap scores or any test-topic information. **[rev 2]** Dry run first, spend cap per round, 5 rounds max. After each round, log dev and test-topic scores to a file the improver cannot read; plot divergence as the overfitting check (test topics are scored only by the reporting script, never fed back).

## 8. Phasing

- **Phase 1 (to mid-Feb):** repo, ARC pin and verified hook points, search layer and cache, S and A baselines, matcher/judge, leak guards, hand-labeling, noise floor, loop, B and C, H1/H3 results.
- **Phase 2 (to March):** full 23-stage runs for A and C, integrity checker, H2.
- Phase 2 interfaces (run directory layout, trace format, integrity hooks) are designed now so phase 1 code needs no rework.

## 9. Decided by the team

- Build on ARC; do not write our own pipeline.
- Build the full system (phase 1 and phase 2), starting from the beginning.
- Draw inspiration from paper-orchestra (autorater/literature-synthesis patterns) and self-improving-agents-talk (loop controls); no code copied from the unlicensed talk repo.

## 10. Left to the builder

- Exact ARC patch points, and whether B's lessons can be toggled by config **[verify]**.
- Cache storage format (SQLite or flat JSON), run orchestration and parallelism.
- Matcher embedding model choice and judge prompt wording (frozen after validation).
- Container/VM setup for ARC execution.

## 10b. Revision 2 (after cold review, 2026-11-21)

Agent LLM is on Groq (open-source, old training cutoff) and the judge is Claude (credits). A stale agent model that searches only pre-T papers is weaker, not leaky; it lowers all hit rates, which the null baselines calibrate. The quiz guard also runs a pre-T control (the model should know pre-T findings it could plausibly know) as a sanity check. T stays configurable; revisit after the dry-run. Added: per-run isolation of lessons and caches, container network deny, 3 seeds, a new noise rule, hidden judge scores for the improver, a frozen evaluation round, a defined future pool, null baselines, and a Task 1 go/no-go gate on ARC feasibility.

## 11. Open questions needing the team

1. **Which agent LLM and which judge provider?** Agent model must have a documented training cutoff at least 3 months before T and be available by API today. Needs a decision before the first real run.
2. **What is T?** Proposal fixes only "at least 12 months before scoring". Proposed T = 2025-08-01 **[call]**, which implies an agent model with cutoff no later than 2025-05. This may exclude most current API models.
3. Budget (USD) per run, per round and total, for the spend caps.
4. Semantic Scholar API key available?
5. Is Shaurya already working on parts of this (search layer, runner)? The module split above follows the proposal's ownership but we are building everything here.

## 10c. Revision 3 (2026-11-29, decisions D90, D91, D92)

Framing: the core is the self-improvement loop. Each round the improver makes one readable nudge in a named direction, and every nudge is logged. Real labeled data adds a second, judge-independent evaluation track. Option 2 of the three considered (report-only; guard metric in the gate; real labels as the objective) is the working choice, an assistant call until the team confirms: SYNERGY screening recall is a "must not get worse" check in the gate, SciFact is report-only. Real labels as the main objective was rejected because it would change H1.

1. **Systems: S, A, C.** B is dropped. In phase 1 ARC writes no lessons (D83, zero lessons in stages 1-8 on 5 dry topics), so B equals A. The write-up says so. H3 becomes A vs S and C vs S, exploratory.
2. **Direction ledger.** The improver proposal gains a `direction` field (a short plain-language label, at most 80 characters, angle brackets stripped). After every gate decision, `navigator/loop/ledger.py` appends one row to `<runs dir>/ledger.jsonl` (beside rounds.jsonl and vetoes.jsonl): round, direction, changed path, diff sha256, kept or dropped, fixed-vocabulary reasons, dev gain. The ledger is scoring-side: the improver never reads it, only the existing fixed-vocabulary rejection reasons. The report prints it as a table (which directions helped).
3. **Real-label adapters** in `navigator/reallabel/`, loading local files only (a separate fetch script, run by a human, downloads them; tests use fixtures):
   - SYNERGY (CC0, include/exclude labels per record): a fixed-seed sample per review; the stage-5 screen's include set is scored for recall, precision and work saved over sampling. Sampling is capped because a stage-5 prompt is about 25K tokens and about 13 minutes on the local model.
   - SciFact (claim, cited abstract, support/refute/none): a claim-support accuracy metric for a verifier callable, standing in for ARC stage 6 claim extraction. Report-only.
   - Caveat, stated in the report: SYNERGY is mostly medical and not time-split, so it measures screening quality, not leakage-free discovery.
4. **Gate extension.** `Scores` gains `real_screen_recall: float | None`. When config `loop.real_label_guard` is true, `decide` adds a fifth check: recall may not fall by more than k times its own noise; a missing value fails closed. Default false, because the ARC-stage-5 runner for SYNERGY needs Docker and is built later. Noise protocol metadata includes the flag, so toggling it invalidates old noise files.
5. **Out of scope now:** the Docker runner that feeds SYNERGY records through ARC stage 5 (needs a live run), downloading the datasets, and any change to H1.
