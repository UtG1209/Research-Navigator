# Results and progress log

Kept up to date by the assistant. Facts only; every number below was read from a file or a command in the session. Dates are local. "Plumbing only" means the number checks that the pipeline runs, not a research result.

## 1. Build status (2026-11-30)

- Branch `build/phase1`. About 160 commits. Tests: 1476 passed, 1 skipped in a clean worktree of HEAD after the last fix; in the working tree about 38 tests fail only because of the uncommitted local `navigator/config/base.yaml` (local qwen3:8b settings).
- Systems compared: S (single prompt), A (stock ARC stages 1-8), C (A plus our loop, lessons off, D94). B was dropped (D92) because ARC writes no lessons in stages 1-8 (D83), so B equals A.
- Rev 3 (spec section 10c, plan `docs/superpowers/plans/2026-11-29-rev3.md`), six tasks, each built by one subagent and reviewed by a fresh one, then one whole-branch review and one fix wave:
  1. Drop B (`456c9a6`, fixes `84f3d7a`).
  2. Direction ledger, `navigator/loop/ledger.py`, rows in `<runs>/ledger.jsonl` (`690d81b`, `e6c24e9`, `18e7ba7`).
  3. SYNERGY adapter and screening metrics, `navigator/reallabel/` (`7dbf111`, `5ec0c49`, `94cfb9b`).
  4. SciFact adapter and claim-support metric (`08d8549`, `1020292`).
  5. Optional gate guard on real-label recall, `loop.real_label_guard`, default off (`b335f75`, `d384187`, `cac927b`). Review found a crash at freeze with the guard on; fixed.
  6. Report section for the real-label track, runbook, CLAUDE.md (`2719315`).
  - Final-review fix wave: C runs lessons-off, no frozen lessons store needed (D94, `4b7f6b6`); C vs S in H3, ledger and real-label files committable, wording cleanups (`fd9a59a`).
  - Live fix: do not send temperature to the Anthropic SDK (`e0038d6`, E-L10).
- Not built: the Docker runner that feeds SYNERGY records through ARC stage 5 (so the real-label guard stays off), the SYNERGY and SciFact downloads (a human fetches them).

## 2. Live runs

### 2.1 ARC phase 1 on the local model (2026-11-25 to 2026-11-26)
- ARC stages 1-8 run end to end through the Docker proxy, the host shim and local qwen3:8b. About 29-34 minutes per run on a quiet laptop, about 52 minutes under memory pressure.
- Largest real prompt per stage (tokens), 2026-11-25 run: stage 1 515, stage 2 1115, stage 3 1184, stage 5 26577, stage 6 5231, stage 7 2514, stage 8 3481. Context set to 40960 (D-L1).
- Lessons harvest on 5 dry topics: zero lessons in stages 1-8 (D83).

### 2.2 One-topic plumbing check (2026-11-29, `runs/e2e-dry-1129`)
- Dry topic ML03, systems A and S, seed 0, the Claude judge (claude-haiku-5-5, array mode, judge prompt v2) and the SPECTER matcher.
- Judge mean: A 6.50, S 4.67. Plumbing only, not a result. Spend 0.0145 USD. Gaps per system: 10, degraded retrieval false.
- Pool built from OpenAlex, arXiv and Semantic Scholar after retries (Semantic Scholar returned 429 for about 30 minutes; the cache let retries resume).
- First live call of the Claude judge failed (E-L10, temperature); fixed and rerun; then clean.
- Key scan after the run: none of the three API keys appears in `runs/` or in the run logs.

### 2.3 Real dev baseline (started 2026-11-29 07:07, stopped by the user, resumed 2026-11-30 02:54)
- Command: `run-baseline --live --confirm-live --total-cap 40 --break-lock`, 10 dev topics, 3 seeds, systems A and S. Estimate printed: 30 ARC runs, 30 S runs, 60 judged runs, agent cost 0.00 USD, judge about 1.08 USD.
- All 10 future pools built: 500 papers each (the cap), topics ML01, ML04, ML06, ML14, ML15, ML17, ML20, ML21, ML23, ML25. Window 2025-08-01 to 2026-11-01.
- At the stop on 2026-11-29 about 14:20: 13 of 30 ARC runs finished (ML01, ML04, ML06, ML14 at 3 seeds; ML15 at 2 seeds), about 32 minutes each. No guard failure, no retry.
- Unfinished: 17 ARC runs, then the S runs and the judge scoring. Results will be added here when `dev_baseline/DONE.json` exists.
- COMPLETED 2026-12-01 03:54 (one attempt, rc 0, no OOM, no retry; `runs/loop/dev_baseline/DONE.json` written, judge v2 array mode, not frozen). A 30 of 30 and S 30 of 30 scored. Spend 0.361 USD in this baseline (spend.json). Computed from the score files (gap score = best judge score in the SPECTER top-20 pool, mean over gaps, seeds, then topics): A 5.896, S 6.153, A minus S per topic mean -0.256 (sd 0.563, 10 topics; A higher on 2 topics, lower on 8). Unfrozen judge, array mode, dev topics: a plumbing and calibration reading, NOT a result. S is slightly ahead of stock ARC on this judge; the judge is lenient (D97) so the absolute levels are inflated.
- Resume note: after a kill, `loop.lock` is stale; `--break-lock` is needed once.

### 2.4 Pilot labels (2026-11-30, D95): model-annotated, NOT the real hand labels
- 100 pairs built from the partial dev baseline (system A, dev topics, stratified by judge score) with `navigator.labeling.pilot`; two blind annotators (Opus and Sonnet, each saw only gap and paper text); files in `labeling/pilot/`. The real freeze refuses them by design.
- Annotator means: Opus 4.47, Sonnet 4.57; the Claude Haiku judge mean on the same pairs: 5.33 (the judge is about 0.8 points more lenient). Exact agreement between the annotators 63 of 100, within one point 95 of 100.
- Pilot report (provisional, not for freeze): quadratic kappa between the annotators 0.947, judge vs mean annotator Spearman 0.862, positives (mean annotator >= 7) 19, provisional hit threshold 8 (balanced accuracy 0.84).
- Reading: the judge ranks pairs much like independent annotators do, and its scores are lenient, so the hit threshold will sit at the upper end. The kappa is inflated because both annotators are Claude models given the same rubric; expect a lower human-human kappa. This preview does not replace the 100 human labels.
- Judge vs annotators on the 100 pilot pairs (computed, `labeling/pilot`): mean annotator score by judge score: 1 -> 1.61, 2 -> 2.23, 3 -> 3.12, 4 -> 3.55, 7 -> 5.07, 8 -> 6.07, 9 -> 7.58, 10 -> 8.00. The judge is above the annotators' mean by 3 or more points on 14 pairs and never below by 3 or more. At judge >= 8 and annotators >= 7: both 16, judge only 13, annotators only 3, neither 68 (the judge's hits at 8 are 29, of which 16 are annotator positives). One case: the judge gave 9 to a paper whose abstract was only "Contains fulltext : 322612.pdf (Publisher's version) (Open Access)" (annotators 4.0). Reading: the judge is lenient and can reward a paper judged from its title alone; to be checked with the human labels.
- Array vs pair judge mode on the pilot pairs (computed, `labeling/pilot/pair_scores.json`, 97 of 100 pairs scored in pair mode, 3 failed): mean score array 5.278, pair 4.072, annotators 4.448; mean absolute difference array vs pair 1.371 (29 of 97 identical, 62 within one point); mean pair minus array -1.206. Spearman vs the annotators' mean: array 0.870, pair 0.884. The pre-registered rule (D39) says that if array and pair differ by more than 1.0 on average, the freeze must use pair mode. 1.371 exceeds 1.0, so on the pilot data the rule recommends pair mode. Pair mode costs one judge call per candidate instead of one per gap (20 times the calls) and is closer to the annotators. Decision needed before the freeze (D97). Everything scored so far in the dev baseline used array mode.
- Side finding: building the pairs took about 9 minutes because the matcher reloads SPECTER for each gap (243 loads). Fixed in ec5a670 (one process-wide embedder); the same 100-pair build now takes 13.7 s (measured, `time -p`).

### 2.5 Judge frozen (2026-12-01, D98, D99)
- User decided to validate the judge on model labels. Claude Opus (mean 4.77) and Claude Sonnet (mean 4.66) labeled the 100 real dev pairs blind; opt-in flag `--allow-model-labels` (commits 69eed68, e996e7d); the frozen record carries `label_source: model`.
- Found and fixed first (E-L12, c0b8888): the judge model's hidden thinking ate the token budget. 6 of 100 pair-mode calls failed; 25 of 578 dev-baseline gaps (4.3%) had no judge result; cache had 149 truncated entries (purged). Thinking is now disabled in the Anthropic transport.
- Validation (computed): positives 27 of 100 (label mean >= 7), kappa between annotators 0.499 plain, 0.956 quadratic (the pre-registered rule uses the quadratic one), judge vs label Spearman array 0.884, pair 0.931. Array vs pair mean absolute difference 1.15 > 1.0, so the rule forces pair mode. Frozen: pair mode, threshold 7, balanced accuracy 0.929 (commit 875322d).
- The array-mode dev baseline above (A 5.896, S 6.153) is superseded: unfrozen, thinking on, 25 gaps unscored. Not rescored (it is informational; the noise floor and loop use the frozen judge).
- Caveat: agreement with Claude annotators, not human validity.

## 3. Errors found by running it for real

See `error.md`, E-L1 to E-L10: image build (hatchling), ARC with no model attached, invented stage-4 candidates, search quorum, OpenAlex budget, Semantic Scholar throttling, memory-pressure timeout, Docker name lookup flake, relative runs dir, Anthropic temperature argument. E-L12: the Claude judge's hidden thinking block used the small max_tokens budget (empty or truncated replies); thinking is now disabled in the transport and stale cache entries must be purged.

## 4. Decisions made without the team (assistant calls, need confirmation)

D90 (core is the loop with readable direction nudges), D91 (SYNERGY and SciFact as a second track; user said yes), D92 (drop B; user said yes), D93 (superseded), D94 (C lessons-off). Still open for the team: D82 (scale: suggested 2 seeds and 3 rounds instead of 3 and 5), D86 (Qwen3 training cutoff undocumented).

## 5. Next

1. Dev baseline: DONE (2026-12-01).
2. Export labeling inputs, hand-label 100 pairs (both team members), freeze the judge and threshold.
3. Key papers, noise floor, dev loop (max 5 rounds), human approvals in the loop.
4. One-shot test experiment, then the report.
