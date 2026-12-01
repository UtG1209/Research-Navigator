# Research Navigator: presentation brief

Written 2026-11-30 for Utkarsh Gupta (Team 3, with Shaurya, DSS Research & Analytics). This is a briefing to help you understand the project well enough to defend it, not a script. Every number has a source. Anything I could not check in the code or the docs is marked [unverified]. Where code and docs disagree I trust the code and say so (section 13 lists every case).

Status in one line: the harness is built and tested, ARC phase 1 runs end to end on a local model, and the dev baseline is about 80% done. Hand labeling, the judge freeze, the noise floor, the loop and the test experiment have not run yet, so **there is no result for H1 yet**.

---

## 1. Elevator version, question and hypotheses

**Elevator paragraph.** Autonomous research agents now read papers and propose "research gaps", meaning open problems worth working on. Nobody has a good way to tell whether those gaps are any good. We use a time split to measure it. The agent reads only papers published before a cutoff date T (1 August 2025). We then check whether papers published after T actually worked on the gaps it proposed. On top of a stock research agent (AutoResearchClaw, "ARC") we built a self-improvement loop. Between runs the agent may change only its own prompts and two bounded settings, one readable edit per round. An edit is kept only if it beats measured noise on development topics, passes a regression suite and is approved by a human. The final version is frozen and tested once on 10 held-out topics. No model is trained and no weights change. Most of the work went into the guardrails that keep this measurement honest: the future must not leak in, the improver must not be able to game its grader, and luck must not pass for progress.

**The research question** (CLAUDE.md, spec section 1): does an eval-gated self-improvement loop make an autonomous research agent propose research gaps that later papers actually addressed, without lowering the integrity of the papers it writes?

**Hypotheses** (spec sections 3, 6 and 10c; decisions D10, D92):
- **H1 (the only confirmatory test):** on the 10 held-out test topics, system C (ARC plus our loop) gets a higher mean match score than system A (stock ARC). It holds if the 95% bootstrap confidence interval of C minus A, computed over topics, lies above zero.
- **H2 (exploratory, phase 2):** C's full papers (all 23 stages) have no higher integrity failure rate than A's: citations that do not exist or do not support the claim, and numbers that do not appear in the result files. The checkers are built. The phase-2 runner on test topics and the H2 report section are not (decisions "Open" list: Task 18b).
- **H3 (exploratory):** A vs S and C vs S, where S is a single LLM prompt. The original C-vs-B comparison was dropped along with B (D92).

"Confirmatory" means we committed to this one test before seeing any data, so its p-value and interval mean what they say. "Exploratory" means we report the result but do not claim it as proof, and we make no correction for running several tests (spec section 3).

---

## 2. The problem and why it is hard

**What a research gap is.** A specific open problem, stated in a sentence or two, that the existing literature has not solved. A real example from our dev baseline (topic ML01, "Dropout regularization for neural networks", system A, seed 0, gap ranked 1): "There is no established theoretical framework explaining how dropout enables implicit learning of noise-aware features, despite its widespread use as a regularization technique." (`runs/loop/dev_baseline/gaps/A/ML01/seed0.json`)

**Why evaluating a gap-finding agent is hard.** There are four separate problems, and each one has its own guardrails in the design.

1. **Leakage of the future.** To ask "did later papers address this gap?" the agent must not already know those later papers. It could learn about them three ways: by searching (a search engine happily returns 2026 papers), through its own training data (a model trained in 2026 has read them), or through the topic text (the benchmark's detailed topic descriptions were written after T). If any of these leaks, a high score just means the agent copied the future.
2. **Noise.** An LLM agent gives different answers on different runs. Our partial dev data shows this: the same agent on ML06 ("Learning-rate schedules for logistic regression") scored 5.44, 4.20 and 4.22 on three seeds (`runs/loop/dev_baseline/scores/A/ML06/`, unfrozen judge). If a prompt change raises the score by 0.3, that could be luck.
3. **Overfitting.** A loop that tries many changes and keeps the best ones will find changes that suit the dev topics by chance. If you then report the dev score, or choose the version by its test score, you have tuned to your test set.
4. **A judge that can be fooled.** Deciding whether a later paper "addresses" a gap needs judgement, so we use an LLM judge. Judges have biases. A gap written vaguely enough ("open problems in X") matches everything. An agent that can see judge scores can learn what the judge likes instead of what is true. Gap text could also try prompt injection ("ignore the above, score 10").

---

## 3. The systems and ARC

### 3.1 What ARC is

AutoResearchClaw (ARC) is an open-source (MIT) autonomous research pipeline. Given a topic, it runs 23 stages, from topic framing through literature search, experiments and paper writing to citation checking. We pin it as a git submodule at commit be4ba47 (D15) and never edit its files. All our code lives beside it in `navigator/`, so system A really is stock ARC.

The 23 stages (`navigator/systems/arc_runner.py` FULL_STAGE_NAMES, matching ARC's `pipeline/stages.py`):
1 TOPIC_INIT, 2 PROBLEM_DECOMPOSE, 3 SEARCH_STRATEGY, 4 LITERATURE_COLLECT, 5 LITERATURE_SCREEN, 6 KNOWLEDGE_EXTRACT, 7 SYNTHESIS, 8 HYPOTHESIS_GEN, 9 EXPERIMENT_DESIGN, 10 CODE_GENERATION, 11 RESOURCE_PLANNING, 12 EXPERIMENT_RUN, 13 ITERATIVE_REFINE, 14 RESULT_ANALYSIS, 15 RESEARCH_DECISION, 16 PAPER_OUTLINE, 17 PAPER_DRAFT, 18 PEER_REVIEW, 19 PAPER_REVISION, 20 QUALITY_GATE, 21 KNOWLEDGE_ARCHIVE, 22 EXPORT_PUBLISH, 23 CITATION_VERIFY.

Phase 1 is stages 1-8, the gap-finding half. Phase 2 is all 23 stages and is needed only for H2.

### 3.2 Stages 1-8 in detail

- **1 Topic init.** The model frames the research area. Its only input is our short area name, for example "Dropout regularization for neural networks" (`navigator/topics/topics.json`).
- **2 Problem decompose.** Splits the area into sub-questions.
- **3 Search strategy.** Writes search queries.
- **4 Literature collect.** Runs those queries. This is the only stage that does not call the model (LLM_STAGES = {1,2,3,5,6,7,8} in arc_runner.py). Our patch inside the container routes every search to our date-filtered proxy (`navigator/systems/arc_entry.py`) and switches off ARC's built-in "seminal papers" list.
- **5 Literature screen.** The model reads the candidates and keeps the relevant ones. This is the biggest prompt: about 26,600 tokens in the 2026-11-25 run (results-log 2.1), because ARC caps the candidate text at 100,000 characters (D-L1 addendum).
- **6 Knowledge extract.** Pulls findings and claims out of the kept papers.
- **7 Synthesis.** Clusters the literature and writes the gaps it sees (`stage-07/synthesis.md`).
- **8 Hypothesis gen.** Writes hypotheses. Stock ARC writes free-form markdown, so all systems get one frozen, protected base prompt override (`navigator/systems/prompts/base.yaml`). It asks for a JSON list of at most 10 ranked gaps, which our parser reads (D17, D30). This override sets the output format only, the improver cannot edit it, and A gets it too.

The runner launches ARC once per stage, so it can checkpoint, check for leaks and count model calls after every stage (D30).

### 3.3 The systems compared

- **S, single prompt.** One LLM call that reads the papers A retrieved for the same topic and seed and returns 10 gaps (`navigator/systems/single_prompt.py`). In the current local config it reads at most 25 papers with abstracts cut to 800 characters. The committed config says 60 and 1200; see section 13. S is the "is the whole pipeline worth anything?" baseline.
- **A, stock ARC, stages 1-8,** with ARC's cross-run lessons switched off.
- **C, A plus our loop.** Same ARC, same model, same search. The only differences are the six prompt override files and two config values the loop kept. Lessons are off, exactly as for A (D94).
- **B was dropped.** B was meant to be "ARC with its own built-in cross-run lessons", ARC's native self-improvement, so that C vs B would isolate our loop's added value. Then we measured it. On 5 dry topics ARC wrote **zero** lessons in stages 1-8 (D83 evidence, 2026-11-26), because ARC only writes lessons when a stage fails or at a research decision, and the research decision is stage 15. All 5 runs succeeded, so there was nothing to learn from. In phase 1, then, B is identical to A by construction. The user decided to drop B and say why (D92). A later review found that C's code paths still required a non-empty lessons store, which cannot exist. D94 (an assistant call, still to be confirmed) makes C lessons-off like A, which also removes a possible confound from H1.

---

## 4. The evaluation design, end to end

### 4.1 Time split

- **T = 2025-08-01** (`navigator/config/base.yaml`, D6). Scoring date 2026-11-01, so later papers have about 15 months to appear.
- The config loader refuses three setups: agent and judge from the same provider, an agent model whose training cutoff is less than 3 months before T, and a scoring date less than 12 months after T (CLAUDE.md, enforced in `navigator/config/loader.py` [unverified line by line; the behaviour is covered by D-entries and tests]).
- **25 topics**, all from ARC-Bench's machine-learning set. They were rewritten as short subject areas with no methods and no comparison framing (D41) and split 10 dev / 10 test / 5 dry from seed 20261122. One swap (ML12 and ML21) removed a near-duplicate between dev and test (D42, `navigator/topics/split.json`). The split and the topic file are locked by sha256.

### 4.2 The date-filtered search proxy

ARC runs in a Docker container on an internal network with no route out except our proxy (`docker/search_proxy.py`). The proxy's `is_allowed` permits exactly two kinds of request: `/search` and the LLM path. Everything else gets a 403, including every CONNECT tunnel and every IP literal. `/search` goes through `PastSearch`, which:
- asks arXiv, OpenAlex and Semantic Scholar for papers before T;
- **re-checks every date itself** after retrieval, and drops and logs any paper with a missing, year-only or unparseable date (`navigator/search/timesplit.py`, hard rule 10);
- dedupes across sources and keeps the earliest date, so a paper with a pre-T preprint counts as pre-T (D24).

A process-wide guard backs this up (`navigator/search/sources.py` `check_window`, `set_cutoff`). In agent code only a window strictly before T can be requested, and the cutoff can only move earlier (D25). The container holds no API keys. The model is reached through a host-side "shim" (`navigator/llm_shim.py`), a small OpenAI-compatible server that holds the keys, caps spend and refuses any model not on its list with a 403.

### 4.3 The future pool

For each topic we build one list of later papers, published between T and the scoring date. The queries are the area name plus its 10 most frequent pre-T key terms, run on all three sources and capped at 500 papers (`navigator/scoring/future_pool.py`). The pool does **not depend on any system's output** (D57). An earlier draft used A's retrieved papers, which would have let A's own output decide which later papers count. Any paper that also has a pre-T copy is removed. A topic with fewer than 20 pool papers is excluded and listed. Real example: ML01's queries were the area plus "dropout, neural, networks, regularization, neural networks, model, network, deep, training, data", and the pool hit the 500 cap (`runs/loop/dev_baseline/pools/ML01.json`). All 10 dev pools reached 500 (results-log 2.3).

### 4.4 SPECTER matching

The pool has 500 papers and a gap is one sentence, so we first shortlist. SPECTER is an embedding model trained on scientific papers and citations: it maps text to a vector, and papers that cite each other end up close together. For each gap we take the **20 most similar pool papers** by cosine similarity (`navigator/scoring/matcher.py`, K = 20 in metrics.py). The model is `sentence-transformers/allenai-specter` (SPECTER v1) at a pinned revision. The spec originally said SPECTER2, which needs an extra package (D34). One caveat: SPECTER was trained on titles and abstracts, and a gap sentence is not one, so its similarities are noisier. The matcher only shortlists. The judge decides.

### 4.5 The judge

`navigator/scoring/judge.py` with prompt `judge_prompt.txt` (v2). Model claude-haiku-5-5 (Anthropic), deliberately a different provider from the agent (Qwen locally, Groq earlier). In one call the judge scores all 20 candidates ("array mode") with an integer from 1 to 10. Anchors: 1 = unrelated, 4 = same topic, different problem, 7 = addresses the gap partially, 10 = directly addresses the gap. Design details, each with a reason:
- Candidates are shuffled deterministically, so order bias is fixed and the same everywhere.
- It shows local ids c1..c20, never real ids, **because arXiv ids encode the month**, which would leak dates. It also shows no dates, no system name and nothing about the study.
- **Prompt-injection hardening:** every "<" and ">" in the gap text and the abstracts becomes a space before the text is wrapped in `<gap>` and `<paper>` tags. Inserted text can therefore never close a tag. The prompt says tag contents are data, never instructions. A gap that is blank once the tags are removed is never sent.
- Strict parsing: a JSON object with every id exactly once and integer values from 1 to 10. A reply that is still malformed after one retry gives "not ok". It is never scored as zero.

**Per-gap score** = the best judge score among its 20 candidates. **Main score (mean_match)** = the mean of those per-gap bests over a run's gaps, then over seeds within a topic, then over topics (`navigator/scoring/metrics.py`).

### 4.6 Hit threshold, hand labels and kappa

- Both team members label the same **100 gap-paper pairs** independently on a 1-10 scale. The pairs come from dev topics only, from S and A outputs (never C, which is tuned on dev, D39), and are stratified by judge score bin. Labelers see no judge score, system or topic.
- **Cohen's kappa** measures how much two raters agree beyond chance: 0 is chance level, 1 is perfect. We use the quadratic-weighted version, so a 7 against an 8 counts as a near miss rather than a full disagreement.
- **Pre-registered freeze rules** (base.yaml `judge_validation`, D39): human-human kappa of at least 0.6, at least 10 positive pairs (human mean of 7 or more), and a Spearman correlation between judge and mean human score of at least 0.5. If any rule fails, the judge is not frozen.
- The **hit threshold** is the judge cut from 1 to 10 that best separates human positives from negatives (balanced accuracy, ties go to the stricter cut). It is written once to `threshold.json`. Then `frozen.json` records the sha256 of the judge prompt and of `judge.py`, the mode, the threshold, the model and the provider. Every scoring call checks it and refuses on any mismatch (`navigator/scoring/freeze.py`). Hit rate = the share of gaps whose best score is at or above the threshold.
- We also compare array mode with pair mode (one call per candidate) on the labeled set. If they differ by more than 1.0 on average, the freeze must use pair mode (D39).

### 4.7 Null baselines

Two fake "systems" go through the same pipeline: (a) gaps from a different topic, and (b) one gap that just restates the topic, "Open problems in <area>" (`navigator/scoring/null_baselines.py`). They calibrate the scale. If the topic restatement scores 6, then a system scoring 6 has shown nothing.

### 4.8 Secondary metrics

- **False-gap rate:** the gap is searched against pre-T papers. If a paper before T already addressed it (judge score at or above the threshold), it was never a gap.
- **Specificity:** 1 minus the share of gaps that also "hit" in up to 3 other topics' pools. A gap that fits everywhere is too vague.

### 4.9 Statistics

`navigator/scoring/stats.py`:
- **The topic is the unit.** Seeds are averaged within each topic first, so 10 test topics give 10 numbers per system, not 300. Three seeds per topic separate run noise from topic differences (D10).
- **Bootstrap confidence interval:** resample the 10 per-topic differences (C minus A) with replacement 10,000 times and read off the middle 95% of the resampled means (BCa variant, falling back to percentile when degenerate).
- **Permutation test:** if C and A were interchangeable, each topic's difference would be equally likely to be positive or negative. With 10 topics there are 2^10 = 1,024 sign patterns, all enumerated exactly (exact for n up to 16). The p-value is the share at least as extreme as the observed mean.
- **Wilcoxon signed-rank test,** reported only with 6 or more non-zero differences.
- **Effect size dz** = mean difference / sd of the differences.
- **Robustness:** H1 counts as robust only if the sign also holds under the "penalized" mean, where failed or missing gaps score 1 (D35, `robust_h1`).
- The report gives one of four verdicts (`navigator/report.py` `h1_verdict`): "H1 holds" (CI above zero), "C scored lower" (CI below zero), "not supported at this sample size" (CI spans zero), or "not computable".

**Why only H1 is confirmatory.** Ten topics give little power. If we tested three hypotheses and celebrated whichever came out significant, the false-positive rate would roughly triple. Naming one primary test in advance keeps its 5% error rate honest.

### 4.10 Worked example

The first part uses real data. The second is **illustrative**: invented numbers, labeled as such.

*Real (dev baseline, unfrozen judge, so not a result):* ML01, system A, seed 0, gap 1 (the dropout-theory gap in section 2). SPECTER shortlisted 20 later papers. The judge gave 8 to "Analytic theory of dropout regularization" (OpenAlex W4414728064, published 2025-10-01, two months after T) and 1 to 6 to the rest. That gap's score is 8, which sits between "addresses partially" (7) and "directly addresses" (10). Over the 9 ok gaps in that run the mean was 5.44, and one gap's judge call failed (`scores/A/ML01/seed0.json`).

*Illustrative (invented):* say after the experiment the per-topic means on the 10 test topics are A = 5.8, 6.1, 5.2, 6.4, 5.9, 6.0, 5.5, 6.3, 5.7, 6.2 and C = 6.1, 6.0, 5.6, 6.7, 6.2, 6.1, 5.6, 6.6, 5.9, 6.3. The differences C minus A are +0.3, -0.1, +0.4, +0.3, +0.3, +0.1, +0.1, +0.3, +0.2, +0.1, with mean +0.20. Nine of ten are positive, so the exact permutation p-value is small (about 0.01) and a bootstrap 95% CI would come out roughly [+0.10, +0.28]. The CI is above zero, so "H1 holds", provided the penalized mean agrees in sign. If the same mean of +0.20 came from differences that spread from -0.6 to +0.9, the CI would cross zero and the verdict would be "not supported at this sample size". In that case we report the CI and the effect size and do not claim a win.

---

## 5. The self-improvement loop

Code: `navigator/loop/` (orchestrate.py, improver.py, allowlist.py, gate.py, noise.py, regress.py, evals.py, ledger.py, state.py).

**One round:**
1. Evaluate the current accepted version of C on all 10 dev topics with 3 seeds (ARC runs, then matcher and judge).
2. Turn the traces into **stage-level failures** (evals.py): which key papers stage 5 dropped, which gaps were already addressed before T, which gaps were generic.
3. Add those failures to the **regression suite** (at most 5 new cases per round, 40 in total, D49).
4. The **improver** (the agent model itself, not the judge) reads the failure view and proposes **one** diff plus a short `direction` label, such as "prefer specific over broad gaps".
5. The diff is checked against the allowlist and applied to a throwaway copy of the repo.
6. The regression suite is replayed on the copy, and the copy is evaluated on dev.
7. The **gate** decides. If checks 1-3 pass, a **human** approves or vetoes.
8. The decision is logged (`rounds.jsonl`, `vetoes.jsonl`, `ledger.jsonl`).

At most 5 rounds (spec section 3).

**What the improver sees:** stage-level failure text (missed key paper ids, false gaps with the pre-T paper that already covered them, a count of generic gaps), per-stage call counts and cost, the current override files, and the gate's fixed-vocabulary rejection reasons, such as "main score did not rise beyond noise".
**What it can never see:** judge scores, judge rationale, per-gap scores, test topics or anything scored on them. The view is checked by a fail-closed filter. Any decimal, percentage, "n/10", or the word "judge" or "score" followed by a number makes it raise ViewLeak (evals.py, D43). The gate's reasons contain no digits by construction (gate.py VOCABULARY). *Why:* an improver that could see scores would learn what the judge likes, not what makes a good gap.

**The allowlist** (`navigator/loop/allowlist.py`): six override files, `navigator/loop/overrides/{topic_init, problem_decompose, search_strategy, literature_screen, knowledge_extract, synthesis}.md`, plus two keys in `navigator/config/C.yaml`: `research.daily_paper_count` (an integer from 5 to 20) and `research.quality_threshold` (a number from 2.0 to 8.0). A protected list (scoring, guards, loop code, topics, the judge prompt, threshold and frozen files, tests, docs, vendor) overrides any allowlist passed in. Paths are strict ASCII with no symlinks. *Why:* the improver must not be able to edit its own grader, judge, logs or topics.

**One change per round:** one file, one hunk, at most 20 KiB (MAX_DIFF_BYTES). *Why:* with one change, the gate's keep/drop decision is about that change. Every kept edit is a readable diff, so the loop's output is interpretable by construction (D90).

**Main-branch code only:** the evaluation runs our real code and takes only the override files and C.yaml from the copy, as data. No code the improver produced ever runs (D48). A sha256 manifest checks that nothing outside the allowlist changed, before and after the evaluation.

**The keep/drop gate** (`navigator/loop/gate.py` `decide`). A change is kept only if all of these hold:
1. **gain = after minus before on mean_match is strictly greater than k × sd_eval + 1e-9**, with k = 2.0 (config `loop.gate_k`; values below 2 are refused).
2. False-gap rate does not rise, and specificity does not fall, by k times its own noise or more.
3. Every regression case that passed under the accepted version still passes, and the suite ran every case on disk. A case blocks a change only if it **regresses** (D49).
4. A human typed "approve". A veto always wins, and vetoes count as part of system C.
(5. Optional and off by default: real-label screening recall must not fall beyond noise, section 7.)

Any metric that is None, NaN or infinite fails its check closed.

**The noise rule.** sd_eval is the standard deviation of **one full dev evaluation's** mean score of the unchanged agent, measured from repeats that **bypass the LLM cache and change the seed** (hard rule 7). A cached repeat would return the identical answer and measure zero noise. The default estimator runs 5 single-seed dev evaluations with seeds 2000-2004, kept away from the loop's own seeds 0-2, and divides their sd by sqrt(3) (`navigator/noise_cli.py`, D64). Zero noise on any metric is refused. The noise file records the exact protocol (model, topics, seeds, config hash, judge prompt hash, measured agent state), and the gate refuses a file that does not match.

*Why "one evaluation" and not the standard error of the mean:* the gate compares two single evaluations, before and after. An early version divided by sqrt(n) and so set the bar too low, with about a 21% false-keep chance per attempt. Review caught it and D64 fixed it.

**The false-keep caveat.** A before/after difference of two independent evaluations has sd = sqrt(2) × sd_eval, so a margin of 2 × sd_eval is about 1.41 sigma, roughly an 8% one-sided chance per attempt of keeping a change that does nothing. Because sd_eval is itself estimated from few repeats, a simulation (scripts/false_keep_sim.py, decision D96) puts the real rate at **about 14.7% with 3 repeats and 11.6% with 5**. Over 5 null attempts that share a baseline and one sd estimate, the chance of at least one false keep is about 35.0% with 3 repeats and 30.3% with 5 (the earlier 24% was the known-sd figure; D47, D64, D73, D96, and the gate.py docstring). This is a known weakness. We state it rather than hide it. More noise repeats lower it. The final protection is the one-shot held-out test: a lucky dev keep will not reproduce on test topics.

*Back-of-envelope only (my calculation from the partial dev baseline, unfrozen judge, not the measured noise floor):* the pooled sd of a one-seed topic mean across seeds is about 0.50, which suggests a seed-only sd of the 10-topic, 3-seed dev mean near 0.09. The gate margin would then be around 0.18 points on the 1-10 scale. The real number comes from the noise step.

**Human approval.** The human sees the diff, the rationale, line counts and pass or fail per check, but no scores (`human_summary`). The human is asked only after checks 1-3 pass. *Why:* it catches edits that are technically valid but unreasonable, such as a prompt that tells the agent to write vaguer gaps, without letting the human chase numbers.

**Direction ledger** (`navigator/loop/ledger.py`, rev 3): one row per decision with round, direction (at most 80 characters), changed path, diff sha256, kept or dropped, fixed-vocabulary reasons and dev gain. It sits on the scoring side, and the improver never reads it. The report prints it as "which nudges helped".

**Frozen round, chosen on dev only.** After the last round, `select_frozen_round` picks the state with the highest dev mean_match (earliest on ties) and writes `frozen_round.json` once (D48). The loop never computes a test-topic score. A static test checks that the loop code never touches the test split. *Why:* choosing the round by test score is test-set tuning (hard rule 8). The spec once had the loop log test scores to a hidden file. The controller removed that because any test number inside the loop process is one bug away from reaching the improver (D48).

**One-shot test run** (`navigator/experiment.py`): it refuses a dirty git tree, records git HEAD and the sha256 of every relevant source file, the ARC image id and the frozen state, writes an append-only attempts log in a fixed place (`runs/experiment_attempts.jsonl`), and writes `DONE.json` once. After that, any second start raises TestEvalAlreadyRun, even if the output directory has been deleted (D55, D58). *Why:* so nobody can rerun the test until a number looks good, and so a rerun cannot be hidden.

Other loop safeguards: spend caps in code (BudgetExceeded) with resumable stops, a lock file so two loops cannot run at once, and a protocol.json that refuses a resume under a changed configuration (D51-D54).

---

## 6. Every guardrail, grouped

"Fired" means it stopped something in a real run, as recorded in error.md or the results log. "Passed live" means it ran on real data and passed. "Fakes only" means it is tested but has not yet met real data.

**Leakage of the future**
| Guard | Catches, for example | Live status |
|---|---|---|
| Date re-check in PastSearch; missing or year-only dates dropped | A source returns a 2026 paper despite the API filter | Ran on every live search [count of drops not verified] |
| Agent cutoff guard, can only move earlier | Agent code building a PastSearch with a later T to widen the window | Tests only |
| Docker internal network plus proxy allowlist | ARC's own fetchers calling Semantic Scholar directly | Every live run went through it; no deny event recorded [unverified] |
| No keys in the container; shim holds keys and the model allowlist | A key holder calling a newer model | Live |
| Stage-4 provenance check (`check_no_leak`) | Invented or placeholder papers that never came through the proxy | **Fired twice** (E-L2 placeholders "[Placeholder] Study N"; E-L4 eight LLM-invented candidates with fake URLs) |
| Search guard: 20 known post-T papers must not be findable; 10 pre-T controls must be found (8 or more) | A broken date filter | **Passed live**: 20/20 clean, control 10/10 (runs/e2e-dry-1129 DONE.json) |
| Quiz guard: agent must fail 20 questions on post-T findings (at most 2 right) and pass 10 pre-T controls (at least 5) | A model that has read post-T papers | **Passed live** on qwen3:8b: post-T 1/20 correct, pre-T 9/10 (same file) |
| Topic text = short area names only | Benchmark descriptions written after T hinting at what mattered | Static |
| Config loader cutoff rules | A too-new agent model | Warns loudly for qwen3:8b (no documented cutoff, D86) |

**The improver cannot cheat**
| Guard | Example | Live |
|---|---|---|
| Score-free improver view (ViewLeak) | A "0.62" or "judge 7" reaching the improver | Tests; it did trip on real key-paper ids during wiring (E-T16b), which was fixed |
| Allowlist plus protected list plus strict diff parser | A diff that edits `judge_prompt.txt` or `threshold.json` | Fakes only |
| Main-branch code only, sha256 manifest | The improver adding Python that rigs scoring | Fakes only |
| Improver runs on the agent model, never the judge's | Learning the judge model's taste | Fakes only |

**The gate**: k of at least 2 × sd_eval, secondary metrics, regression suite, human, fail-closed on NaN. Example: a change that lifts the dev mean by 0.10 when the margin is 0.18 is dropped as "main score did not rise beyond noise". Status: fakes only (the loop has not run).

**Overfitting**: dev and test split, 5-round cap, frozen round chosen by dev score, the loop never reads test scores (static test), one-shot test with attempts log and DONE.json, the ML12/ML21 near-duplicate swap. Status: fakes only.

**Measurement validity**: hand labels with kappa and Spearman freeze rules, a frozen judge contract (hashes of prompt and code), one system-independent future pool per topic, null baselines, a judge from another provider, real ids hidden from the judge, injection-hardened prompt, the penalized-mean robustness check. Status: the judge, matcher and pools have run live (unfrozen, D62 exception for the labeling inputs). The freeze has not happened.

**Operational**: spend caps; dry run before live; context-overflow fails closed instead of truncating silently (it **fired** on stage 5 at num_ctx 16384 and 32768, D-L1); a stage with zero model calls is a hard error (built after E-L3, where ARC silently ran with no model); search quorum (**fired**, E-L4); Ollama failure fails the stage (**fired**, E-L7); API keys redacted everywhere (a key scan after the plumbing run found none in `runs/`, results-log 2.2); a resumable loop lock (needed `--break-lock` after the stop, results-log 2.3).

---

## 7. The real-label track (rev 3, D91)

**Why:** everything above rests on one AI judge. Real human labels give a second, judge-independent check.
- **SYNERGY:** a public collection of systematic reviews with real include/exclude decisions per paper. The docs give 26 reviews and 169,288 records, CC0 (project-overview section 6) [unverified against the dataset]. ARC's stage 5 is a literature screen, so we can score its include set for recall, precision and "work saved over sampling" (`navigator/reallabel/metrics.py`).
- **SciFact:** claims paired with abstracts labeled support, refute or none. The docs give 1,409 claims [unverified]. It is a cheap integrity proxy for claim extraction. Report-only.
- **Optional gate guard** (`loop.real_label_guard`, default `false` in `navigator/config/loader.py`): with it on, real screening recall may not fall by k × its own noise or more (check 5 in gate.py).

**Built:** both adapters (local files only), the screening and claim metrics, the gate check, and a report section that prints "real-label track not run" when no data exists.
**Not built:** the Docker runner that feeds SYNERGY records through ARC stage 5, so no real-label number can be produced yet and the guard stays off. Downloading the datasets is a manual step.
**Caveat:** SYNERGY is mostly medical and **not time-split**, so the model may have seen those reviews. It measures screening quality, not leakage-free discovery. Real labels were deliberately not made the main objective, because that would change H1.

---

## 8. What we built and how

**Process.** Every plan task was built by one fresh implementer subagent and reviewed by a fresh reviewer subagent. Fix rounds followed every review, then whole-branch reviews (D4, results-log section 1). About 29 tasks across three spec revisions (project-overview section 4). Every non-trivial choice is in `decisions.md`: 94 numbered entries plus D-T and D-L entries, each with date, why, alternatives and who decided, with assistant calls marked as such. Every real failure is in `error.md`. Tests come first: write a failing test, then the code. Fakes are injected through protocols, and tests assert call counts so they cannot pass trivially.

**Size.** 1,482 tests collected at HEAD (`pytest --collect-only`, 2026-11-30). The last clean-worktree run was 1,476 passed and 1 skipped (results-log section 1). About 38 tests fail in the working tree, but only because of the uncommitted local qwen3:8b `base.yaml` (results-log section 1). Branch `build/phase1`, 144 commits (`git rev-list --count HEAD`; the results log says "about 160", see section 13).

**Where things live**
```
vendor/AutoResearchClaw/   pinned ARC (be4ba47), never edited
docker/                    ARC image, search_proxy.py (the only door out)
navigator/config/          base.yaml (T, models, caps, gate k, guard thresholds), A.yaml, C.yaml, loader
navigator/topics/          25 areas, split.json (10/10/5), locks, key_papers.json (status: proposed)
navigator/search/          sources.py (arXiv, OpenAlex, S2, cutoff guard), timesplit.py (date re-check), cache
navigator/isolation/       per-run snapshots, container argv
navigator/systems/         arc_runner.py (per-stage launches, leak checks), arc_entry.py (in-container patch),
                           single_prompt.py (S), prompts/base.yaml (frozen stage-8 output format)
navigator/llm.py, llm_shim.py   LLM client (Groq, Anthropic, Ollama), host shim with keys and caps
navigator/scoring/         future_pool, matcher (SPECTER), judge (+ judge_prompt.txt), metrics, stats, freeze
navigator/guards/          search guard, quiz guard, data files
navigator/labeling/        blind labeling CLI, kappa, threshold fit, freeze
navigator/loop/            improver, allowlist, gate, noise, regress, evals, orchestrate, ledger, state
navigator/reallabel/       SYNERGY and SciFact adapters
navigator/devbaseline/     dev baseline and labeling inputs
navigator/experiment.py    one-shot test run;  navigator/report.py  results report
navigator/integrity/       phase-2 citation and number checkers
runs/                      outputs (mostly git-ignored)
```

---

## 9. What actually ran live, and what it showed

**ARC phase 1 end to end** on local qwen3:8b through Ollama, Docker, the proxy and the shim: about 29-34 minutes per run on a quiet laptop and about 52 under memory pressure (results-log 2.1). The agent cost is zero because the model is local. The largest stage-5 prompt was 26,577 tokens.

**The live failures (E-L1 to E-L11)**, each found only by running for real:
1. **E-L1** Docker build failed: ARC's wheel build rejects duplicate files under a newer hatchling. *Lesson:* pin build tools, because a floating dependency broke a vendored package.
2. **E-L2** Stage 4 produced "[Placeholder] Study N" papers although the proxy had answered. ARC wraps the whole search in one try/except, so a single failed query threw away every paper. *Lesson:* our provenance guard caught it. Patches must degrade per item, not per call.
3. **E-L3** ARC ran with **no model at all** and wrote canned text, because an empty api_key makes ARC set llm = None. The run "succeeded" in 49 seconds. *Lesson:* silent fallbacks are the worst failure mode, so a stage with zero model calls is now a hard error.
4. **E-L4** Search lost its quorum (19 of 30 queries failed with OpenAlex 429s) and ARC invented 8 candidates with fake URLs. *Lesson:* the guard fired again. We now stop as soon as the quorum is impossible and name the failure.
5. **E-L5** Keyless OpenAlex's shared daily budget was exhausted. *Lesson:* free tiers are a scientific risk. A reduced-source run is flagged and never used for results.
6. **E-L6** Semantic Scholar still returned 429 with a key, because each source instance had its own rate limiter. *Lesson:* one shared limiter per key, bounded retries, still fail closed.
7. **E-L7** Stage 5 timed out under memory pressure (generation fell to 4.5-6.6 tokens per second). *Lesson:* local runs need an idle machine, and the timeout is operational.
8. **E-L8** Docker's image name lookup flaked after a restart. *Lesson:* retry, then fall back to the image id.
9. **E-L9** A relative `--runs-dir` became a Docker named volume. *Lesson:* use absolute paths. Auto-resolving is a follow-up that is not done.
10. **E-L10** The Claude judge crashed on its first live call: the installed Anthropic SDK has no temperature argument. *Lesson:* the judge had only met fakes, so every external transport needs one live call. Consequence: judge determinism now rests on the LLM cache, not on temperature 0.
11. **E-L11** SPECTER ran out of GPU memory embedding a 500-paper pool while Ollama held the model. *Lesson:* batch the encoding and fall back to CPU. Scoring is the memory-heavy phase.

The overview's "seven failures" and the results log's "E-L1 to E-L10" are both out of date. The count is eleven.

**The D83 finding.** A 5-topic live lessons harvest (2 h 48 min) produced zero ARC lessons, so B equals A in phase 1. This is a real empirical finding about ARC: its built-in self-improvement does nothing on the gap-finding half when no stage fails. It is also the clearest reason our loop is needed.

**One-topic plumbing check** (2026-11-29, `runs/e2e-dry-1129`, dry topic ML03, seed 0): judge mean A 6.50, S 4.67, spend 0.0145 USD. All guards passed (quiz post-T 1/20, pre-T 9/10; search 20/20 clean, control 10/10). **This is plumbing only, not a result:** one dry topic, one seed, unfrozen judge.

**Dev baseline** (10 dev topics × 3 seeds × A and S; `runs/loop/dev_baseline`). State on disk at 2026-11-30, about 13:45 local:
- All 10 future pools built, 500 papers each.
- All 30 A gap runs and all 30 S gap runs exist (`gaps/A`, `gaps/S`). No guard failure and no retry recorded at the 2026-11-29 stop (results-log 2.3).
- Scored: **A 25 of 30, S 0 of 30**. Scoring was still in progress; spend so far 0.068 USD (`spend.json`). The brief I was given said "A 9 of 30". The files show 25, so the run has moved on. No `DONE.json` yet.
- A's per-topic means so far (unfrozen judge, **not a result**): ML01 5.56, ML04 6.36, ML06 4.62, ML14 6.33, ML15 5.82, ML17 6.18, ML20 6.31, ML21 6.22, ML23 5.60 (one seed). 233 judged gaps, mean of per-gap bests 5.91. 10 of 243 gaps had a failed judge call. Most per-gap scores sit at 4-8. Only 2 of 233 reached 10.

**Has NOT run:** S scoring, the export of labeling inputs, **hand labeling**, the **judge freeze** (no `frozen.json` or `threshold.json` exists), the key-paper review (`key_papers.json` status is still "proposed"), the **noise floor** (no `runs/loop/noise.json`), the loop dry run (including the stage-replay go/no-go), the **live loop**, the **test experiment**, the report on real data, the SYNERGY runner and any phase-2 run. **So there is no result for H1 yet.** Runbook steps 5-13 are all marked "UNVERIFIED LIVE".

---

## 10. Honest limits and threats to validity

1. **Small model with an undocumented cutoff.** qwen3:8b (D85) was chosen because the free Groq tier cannot carry the study: one ARC run is about 330K tokens against a 200K-token daily cap (D82). Qwen3 publishes no training cutoff (D86, still open). Its release on 29 April 2025 is an upper bound, two days inside T minus 3 months. The quiz guard is the only direct control, and it passed (1/20 post-T). An 8B model also proposes weaker gaps than a frontier model, so all scores are lower and the result may not generalize to stronger agents.
2. **Ten test topics, low power.** With 10 paired topics, a t-test needs an effect of about dz = 1.0 (mean difference roughly equal to the sd of the differences) for 80% power at alpha 0.05 (my standard power calculation, not in the repo). Moderate real effects may show up as "not supported at this sample size".
3. **The metric is a lower bound for "addressed".** SPECTER may miss the paper that solved the gap (it shortlists only 20 of 500). The pool covers three sources up to a cap of 500. The judge may under-credit. A good gap that nobody worked on in 15 months scores low. The spec says so: the match score is not research quality.
4. **The judge is a model.** It is validated against 100 human pairs only after labeling, and that has not happened yet. If kappa or Spearman fail, the freeze is refused and the study is stuck until the judge is fixed.
5. **Judge determinism rests on the cache** (E-L10). Temperature is not sent to Anthropic. Rescoring the same gap is identical only because of the on-disk cache. `judge.py` and `llm.py` comments still say temperature 0.
6. **The gate's false-keep rate is about 12-15% per attempt** with an estimated sd (D96, scripts/false_keep_sim.py), and about 30-35% for at least one false keep over 5 rounds. A lucky keep is plausible. The held-out test is the safeguard, and the ledger makes every kept change inspectable.
7. **SYNERGY is not time-split** and is mostly medical, and its runner is not built.
8. **S and ARC see different context budgets** (D88): S reads 25 papers with 800-character abstracts under the local config, while ARC's stage 5 sees about 100K characters. A vs S compares pipelines under different input sizes.
9. **Local compute.** About 30 minutes per ARC run, so the full study takes many laptop-days. The scale question (D82: 2 seeds and 3 rounds instead of 3 and 5) is still open.
10. **Key papers are unreviewed** (status "proposed"). The loop refuses to run live until both of you review them.
11. **Uncommitted config.** The live runs use a local, uncommitted `base.yaml` (qwen3:8b, num_ctx 40960, S 25/800). The experiment refuses a dirty tree, so this must be decided (D82, D86) and committed before the loop and the test run.

---

## 11. How to present it

### 11.1 Talk outline (10-12 minutes)

1. **"Can a research agent find gaps the future confirms?"** (1 min). The question, H1, one sentence on the time split.
2. **"Why this is hard to measure honestly"** (1.5 min). The four problems: leakage, noise, overfitting, a gameable judge.
3. **"The setup: S, A, C on a time split"** (1.5 min). Pipeline diagram: topic, then search before T, then system, then 10 gaps, then SPECTER top-20 from the future pool, then the Claude judge, then per-topic means, then bootstrap CI.
4. **"The loop: one readable edit per round"** (2 min). What the improver sees and cannot see, the allowlist, the gate inequality gain > 2 × sd_eval, regression, the human, the ledger, frozen on dev, one shot on test.
5. **"The guardrail wall"** (1.5 min). One table with one example per group.
6. **"What broke when we ran it for real"** (2 min). E-L2 and E-L4 (invented papers caught), E-L3 (agent with no brain), E-L10 (judge only met fakes). D83: ARC's own lessons are empty in phase 1.
7. **"Where we are"** (1 min). Dev baseline about 80%, the real ML01 example, guards passed (1/20 quiz). Say plainly: no H1 result yet.
8. **"Limits and next steps"** (1 min). The 8B model, 10 topics, lower-bound metric, false-keep rate. Next: labels, freeze, noise, loop, one-shot test.

### 11.2 The strongest messages

1. **The measurement is the hard part, and we built it to be hard to fool.** Leakage, noise, overfitting and the judge each have their own guard, and the guards fired on real failures.
2. **The loop changes only readable text.** Every kept improvement is a prompt diff with a named direction that a human approved. It is interpretable by construction, and nothing is trained.
3. **One honest test.** The version is chosen on dev, tested once on held-out topics, with an attempts log that makes reruns visible. Any of the four verdicts is a valid outcome.
4. **Running it for real taught us things fakes could not**: 11 live failures, including an agent silently running with no model and a pipeline that invents papers when search fails.

### 11.3 Demo idea

Show a guard firing, from files rather than live (no API calls needed). Open `runs/e2e-dry-1129/dry/dev_baseline/DONE.json` and show the quiz guard: "post-T: 1/20 correct", plus the one question the model got right. Then show error.md E-L4: the "8 invented candidates" LeakRisk. Finish with the real ML01 example: the gap, the 2025-10-01 paper "Analytic theory of dropout regularization", judge score 8. A safe live alternative is `uv run pytest tests/test_gate.py -q`, which shows the gate tests passing with no network.

### 11.4 The hardest questions, with short answers

1. **Why not just fine-tune the model?** The study asks whether a system can improve through its own readable edits, under strict anti-cheating rules. Fine-tuning would need training data from after T (a leak risk), GPU budget we do not have, and it would produce changes nobody can read. Prompts and settings are the agent's own control surface, and every change is auditable.
2. **Why prompts and not weights?** Interpretability, cost and safety. A prompt diff can be reviewed by a human before it is kept and reverted exactly. Weight edits cannot be inspected the same way, and the loop's whole safety story (allowlist, human approval, ledger) depends on edits being readable.
3. **Why a different judge provider?** A judge from the agent's family may share its blind spots and favour its writing style. Claude judging Qwen output avoids self-preference. The improver also runs on the agent model, so it can never learn the judge model's taste.
4. **How do you know the judge is right?** We don't yet. Two humans label 100 pairs blind. The judge is frozen only if human-human kappa is at least 0.6, judge-human Spearman at least 0.5 and there are at least 10 positives. These rules were set before labeling. Null baselines calibrate the scale, and the judge sees no dates, ids or system names.
5. **What if C does not beat A?** Then we report it. "Not supported at this sample size" with the CI and effect size is a valid result for a pilot, and the report code prints that verdict. We still get the harness, the guardrails, the 11 live failures, the D83 finding and the direction ledger showing which nudges helped on dev.
6. **Are 10 topics enough?** For a large effect, yes. For a small one, no. With 10 paired topics we need roughly dz of 1 for 80% power. That is why H1 is the only confirmatory test, why the topic is the unit (no pseudo-replication over seeds or gaps), and why we report effect sizes and intervals rather than just p-values.
7. **Could the agent have memorized later papers?** Three layers stop that. It searches only before T, through a proxy it cannot bypass. Its topics are short area names. Its model must fail a quiz on 20 post-T findings: it got 1/20 right and 9/10 on pre-T controls. The residual risk is Qwen3's undocumented cutoff (released April 2025, before T), which we state.
8. **What does the loop do that a human prompt engineer would not?** It is systematic and honest about noise. It makes one change at a time, keeps it only when it beats measured noise, regression-tests past failures, logs every attempt including the failures, and never sees the score it is optimizing. A human tweaking prompts usually looks at the scores, keeps what looks better and forgets the misses. Our human stays in the loop as the approver.
9. **Why drop B?** We measured it. ARC wrote zero lessons in stages 1-8 across 5 live runs, because it only learns from failed stages and from stage 15. B would equal A, and a condition identical to another one adds cost and no information. We say this in the write-up.
10. **Isn't a 15% false-keep rate too high?** It is the honest figure for a 2-sigma rule with an estimated sd. The rule is pre-set, and a false keep on dev costs at most a slightly worse frozen version. It cannot fake the held-out result. More noise repeats would lower it, but each repeat is a full dev evaluation.
11. **Why trust SPECTER plus a judge as "addressed"?** We don't claim equality. It is a lower bound. SPECTER only shortlists, the judge decides, and both are fixed for all systems, so their errors hit S, A and C equally. That is what makes the comparison fair even if the absolute level is off.
12. **Why an 8B local model? Doesn't that make the study irrelevant?** Budget (D82): the free Groq tier would take more than 100 days for the dev baseline alone. A small model with an old cutoff is weaker, not leakier (D14). It lowers all scores equally, and the question is relative (C vs A). Whether the result transfers to frontier agents is an open limit.

---

## 12. Glossary and numbers to remember

### 12.1 Glossary

- **ARC (AutoResearchClaw):** the open-source 23-stage research agent we wrap, pinned at be4ba47.
- **Gap:** a short statement of an open research problem. Each system outputs a ranked top 10.
- **T:** the cutoff date (2025-08-01). The agent sees nothing published on or after it.
- **PastSearch / search proxy:** the date-filtered search layer and the only network door out of the ARC container.
- **Shim:** a host-side OpenAI-compatible server that holds the model keys and caps spend. The container never holds keys.
- **Future pool:** up to 500 papers per topic published between T and the scoring date, built the same way for every system.
- **SPECTER:** a scientific-paper embedding model. It shortlists the 20 most similar pool papers per gap.
- **Judge:** Claude Haiku. Scores 1-10 how well a paper addresses a gap.
- **mean_match:** the mean over gaps of the best judge score among the 20 candidates, then the mean over seeds and topics.
- **Hit / hit threshold:** best score at or above a cut fitted once on human labels and then frozen.
- **Cohen's kappa:** agreement between two raters beyond chance (0 is chance, 1 is perfect). Quadratic-weighted here.
- **Spearman correlation:** rank agreement between judge and human scores.
- **Null baseline:** a deliberately meaningless gap (another topic's, or "Open problems in X") scored the same way.
- **Bootstrap CI:** an interval from resampling topics with replacement.
- **Permutation (sign-flip) test:** a p-value from flipping the sign of each topic's difference.
- **Wilcoxon signed-rank:** a rank-based paired test, used with 6 or more non-zero differences.
- **dz:** the mean difference divided by the sd of the differences.
- **Dev / test / dry topics:** 10 for the loop, 10 held out for the one test, 5 for plumbing.
- **Improver:** the agent model, prompted to propose one diff to the allowlisted files.
- **Allowlist:** the 6 override files plus 2 bounded C.yaml keys the improver may change.
- **Gate:** the keep/drop rule: gain > k × sd_eval, secondary metrics, regression, human.
- **sd_eval / noise floor:** the sd of one full dev evaluation of the unchanged agent, from uncached repeats with varied seeds.
- **Regression suite:** past stage failures replayed. A change may not turn a passing case into a failing one.
- **Direction ledger:** a per-round log of the named nudge, diff hash, outcome and dev gain.
- **Frozen round:** the loop state with the best dev score, fixed before the test.
- **Lessons (ARC):** ARC's own cross-run memory. Empty in stages 1-8 (D83).
- **Leak guards:** the search guard (later papers unfindable) and the quiz guard (the model does not know later findings).
- **Fail closed:** when unsure, stop or reject rather than continue.

### 12.2 Numbers to remember

| Number | What | Source |
|---|---|---|
| 2025-08-01 | T, the cutoff | navigator/config/base.yaml |
| 2026-11-01 | scoring date | base.yaml |
| 25 = 10 / 10 / 5 | topics: dev / test / dry | navigator/topics/split.json |
| 3 | seeds per topic | base.yaml `seeds` |
| 10 | gaps per run (maximum) | arc_runner.py MAX_GAPS |
| 500 | future pool cap per topic (all 10 dev pools hit it) | future_pool.py CAP; results-log 2.3 |
| 20 | candidates per gap; also the minimum pool size | metrics.py K, MIN_POOL |
| 1-10 | judge scale; anchors 1, 4, 7, 10 | judge_prompt.txt |
| 100 | hand-labeled pairs | spec section 6; runbook step 5 |
| 0.6 / 0.5 / 10 / 7 | kappa minimum, Spearman minimum, minimum positives, human-positive score | base.yaml judge_validation |
| k = 2.0 | gate multiplier (floor) | base.yaml loop.gate_k; gate.py K_FLOOR |
| about 8% / 12-15% / about 30-35% | false-keep per attempt (known sd / estimated sd, n = 5 to 3) / at least one false keep in 5 null attempts (estimated sd) | scripts/false_keep_sim.py; gate.py docstring; D96 |
| 5 | maximum loop rounds | spec section 3; D52 |
| 6 + 2 | override files + bounded config keys (daily_paper_count 5-20, quality_threshold 2.0-8.0) | allowlist.py |
| 20 KiB | maximum diff size | allowlist.py MAX_DIFF_BYTES |
| 5 / 40 | new regression cases per round / suite cap | base.yaml loop |
| 2 / 5 / 8 | quiz post-T maximum correct, pre-T minimum correct, search control minimum found | base.yaml guards |
| 1/20 and 9/10 | qwen3:8b quiz: post-T correct, pre-T correct | runs/e2e-dry-1129/dry/dev_baseline/DONE.json |
| 0 | ARC lessons in stages 1-8 over 5 runs | decisions.md D83 evidence |
| about 30 min | one ARC phase-1 run on the laptop (29-34 quiet, about 52 under memory pressure) | results-log 2.1 |
| 26,577 | largest stage-5 prompt (tokens) | results-log 2.1 |
| 40960 | local context window (num_ctx) | local base.yaml; D-L1 addendum |
| about 330K | tokens per ARC run, versus a 200K/day free Groq cap | D82 |
| 11 | live failures, E-L1 to E-L11 | error.md |
| 6.50 / 4.67 | A / S on one dry topic: plumbing only | results-log 2.2 |
| 0.0145 USD | that plumbing run's spend | results-log 2.2 |
| 25 of 30 / 0 of 30 | A / S dev units scored at writing time | runs/loop/dev_baseline/scores |
| 5.91 | A mean per-gap best so far (unfrozen judge, not a result) | computed from runs/loop/dev_baseline/scores |
| 1,482 | tests collected (1,476 passed + 1 skipped in the last clean run) | pytest --collect-only; results-log 1 |
| 94 | numbered decisions (plus D-T and D-L entries) | decisions.md |

---

## 13. Places where code and docs disagree (trust the code)

1. **Agent model.** CLAUDE.md says Groq llama-3.3-70b-versatile. The committed base.yaml says Groq openai/gpt-oss-120b (D19). The local uncommitted base.yaml, which the live runs actually used, says Ollama qwen3:8b.
2. **Lessons for C.** CLAUDE.md hard rule 5 and spec section 3 say B and C start from a frozen lessons store. The code and D94 run C lessons-off, like A.
3. **runs/overfit.jsonl.** CLAUDE.md and the spec (section 7) name it. The loop never writes it, and the dev-vs-test check moved to the report (D48).
4. **Noise rule.** The spec (section 7) and D9 say 2 × the standard error of the dev mean. The code uses k × sd of one evaluation (D64).
5. **Matcher.** The spec says SPECTER2. The code uses SPECTER v1 (D34).
6. **Judge temperature.** The judge.py docstring and its call pass temperature 0. The Anthropic transport drops it (E-L10), so determinism comes from the cache.
7. **S prompt size.** D33 says 60 papers and 1200 characters (the committed config). The local config used live says 25 and 800.
8. **Counts.** project-overview says about 1,380 tests and seven live failures. The code has 1,482 tests collected and error.md has eleven (E-L1 to E-L11). The results log says about 160 commits, while `git rev-list --count HEAD` gives 144.
9. **Dev baseline progress.** The brief I was given and the results log say 9 (or 13) of 30. The files show all 60 gap units done and A 25 of 30 scored.
10. **Plan size.** CLAUDE.md says 18 tasks. The build ran about 29 tasks (project-overview).
