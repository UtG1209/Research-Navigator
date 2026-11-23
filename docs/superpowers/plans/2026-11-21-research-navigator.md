# Research Navigator Implementation Plan (rev 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the harness that runs systems S/A/B/C on time-split research-gap finding, scores them against post-cutoff papers, and runs an eval-gated self-improvement loop (phase 1), then full-paper integrity checks (phase 2).

**Architecture:** AutoResearchClaw (ARC) is a pinned submodule used as the pipeline, run in an isolated container; our package `navigator/` wraps it with a date-filtered cached search layer, tracing, scoring, guards, evals and an improver loop. Agent LLM runs on Groq (open-source, OpenAI-compatible API); judge runs on Claude (different provider).

**Tech Stack:** Python 3.12+ (shutil.rmtree onexc, D45), uv, pytest, httpx, pydantic, sqlite3, `groq` SDK, `anthropic` SDK, `sentence-transformers` (SPECTER v1 allenai-specter; originally SPECTER2, which needs the `adapters` package, see D34), scipy/numpy, Docker, ARC (`vendor/AutoResearchClaw`).

**Spec:** `docs/superpowers/specs/2026-11-21-research-navigator-design.md` (includes rev 2)

## Global Constraints

- No model training or fine-tuning, anywhere.
- T in `navigator/config/base.yaml`, default `2025-08-01`. `scoring_date` also config; loader rejects `scoring_date - T < 365 days`. Agent LLM training cutoff must be at least 3 months before T. Agent and judge providers must differ.
- Topic input to the agent is the area name only.
- Same LLM, topics, T, search tools, per-run budget and judge for S, A, B, C.
- 25 ARC-Bench ML topics, split 10 dev / 10 test / 5 dry, frozen in `navigator/topics/split.json`.
- 3 seeds per topic; average within topic first.
- Every ARC run starts from a snapshot: lessons and caches isolated per (system, topic, seed). B and C start from a frozen dev-only lessons store; A has lessons off.
- ARC runs in a container with no network except `PastSearch` proxy and LLM endpoints.
- Improver may write only to the allowlist (ARC prompt overrides and C's config values for stages 1-8). Read-only to it: `navigator/scoring`, `guards`, `loop`, `topics`, `integrity`, judge prompt, `threshold.json`, `runs/overfit.jsonl`. It sees stage-level failures and trace text only: no judge scores, rationale, per-gap scores or test-topic information.
- Max 5 improvement rounds; spend caps per run, per round, total (USD, from config). C is evaluated at one round chosen by dev score alone and frozen before test runs.
- H1 is the only confirmatory test; H2, H3 exploratory.
- Secrets only via `.env` (git-ignored).
- A paper with a missing, year-only or unparseable publication date is dropped and logged.

## Review Focus

- Papers dated exactly T, year-only dates, or arXiv versions revised after T (Task 4).
- Agent returns fewer than 10 gaps, duplicates, or empty-text gaps: score what exists, record the count, never pad (Tasks 6, 9).
- Judge returns malformed or out-of-range JSON: retry once, then record as failed, not 0 (Task 9).
- A topic with fewer than 20 post-T pool papers: excluded from stats and reported, no crash (Tasks 4, 8, 10).
- Groq 429 / network drop mid-run: resume from last completed stage with no duplicate spend (Tasks 2, 6).
- Noise-floor repeats served from the LLM cache (would measure zero noise) (Tasks 2, 14).

---

### Task 1: Repo bootstrap, ARC pin, go/no-go gate, cost estimate

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `.env.example`, `README.md`, `navigator/__init__.py`, `tests/__init__.py`, `docs/arc-hooks.md`, `docs/cost-estimate.md`
- Add submodule: `vendor/AutoResearchClaw`

**Interfaces:**
- Produces: installable package `navigator`; `docs/arc-hooks.md` with verified answers (file:line) to: (1) can ARC's literature stage use an injected search backend; (2) how stages are selected, and can a run stop after stage 8; (3) does stage 8 emit ranked hypotheses and in what file; (4) how prompts are overridden; (5) how B's cross-run lessons are toggled and where they are stored; (6) every other network fetcher or cache ARC uses; (7) can ARC's LLM calls be routed through our `LLM` or at least its base_url and cost reported.

- [ ] **Step 1:** `git init`; add the submodule pinned to a recorded SHA; `.gitignore` covers `.env`, `runs/`, `cache/`, `.venv`.
- [ ] **Step 2:** `pyproject.toml` with deps; `.env.example` lists `GROQ_API_KEY`, `ANTHROPIC_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`.
- [ ] **Step 3:** Failing test `tests/test_smoke.py::test_import`; run `uv run pytest tests/test_smoke.py -v` (FAIL), make it pass.
- [ ] **Step 4:** Read ARC source and write `docs/arc-hooks.md` answering the seven questions.
- [ ] **Step 5 (GATE):** If (1)-(3) cannot be satisfied with a patch of at most one file, stop and bring the team the fallback (wrapper around stage-1-8 functions, or fork). Do not start Tasks 2-18 until the gate passes.
- [ ] **Step 6:** Write `docs/cost-estimate.md`: token and USD estimate for 4 systems x 25 topics x 3 seeds x up to 5 rounds, judge calls included, using Groq and Anthropic current pricing and rate limits (verified at the time, not from memory). State whether a paid Groq tier is required.
- [ ] **Step 7:** Commit `chore: bootstrap repo, pin ARC, record hook points and cost estimate`.

### Task 2: Config, shared types, LLM client

**Files:**
- Create: `navigator/config/base.yaml`, `navigator/config/loader.py`, `navigator/types.py`, `navigator/llm.py`
- Test: `tests/test_config.py`, `tests/test_llm.py`

**Interfaces:**
- Produces in `navigator/types.py` (used by all later tasks): `Paper(id, title, abstract, published: date, source, doi: str | None)`; `Gap(text: str, rank: int)`; `StageScores(screening_recall: float, false_gap_rate: float, specific_rate: float, citations_real: float | None)`; `Scores(mean_match: float, hit_rate: float, false_gap_rate: float, specificity: float, n_gaps: int, n_failed: int)`; `Decision(keep: bool, reasons: list[str])`.
- Produces: `load_config(path) -> Config` with `T`, `scoring_date`, `agent: ModelSpec`, `judge: ModelSpec`, `budgets: Budgets`, `seeds: int = 3`. `ModelSpec(provider: Literal["groq","anthropic"], model: str, training_cutoff: date)`.
- Produces: `class LLM: complete(self, system, user, *, tag: str, use_cache: bool = True, seed: int | None = None) -> Completion`; `Completion(text, input_tokens, output_tokens, cost_usd)`; raises `BudgetExceeded`; retries 429 with backoff; optional `on_call` hook (used by the tracer, Task 3).
- Defaults **[call]**: agent `groq` `llama-3.3-70b-versatile`, cutoff `2023-12-01`; judge `anthropic` `claude-haiku-5-5`. Both names and the cutoff are verified against the provider docs in Step 1 before being trusted.

- [ ] **Step 1:** Verify model ids, cutoff and current rate limits from provider docs; record in `base.yaml` comments.
- [ ] **Step 2:** Tests: `test_rejects_same_provider`, `test_rejects_cutoff_within_3_months_of_T`, `test_rejects_scoring_date_under_12_months_after_T`, `test_budget_exceeded_raises`, `test_cache_hit_makes_zero_transport_calls` (assert fake transport call count), `test_use_cache_false_always_calls_transport`.
- [ ] **Step 3:** Run (FAIL). **Step 4:** Implement with an injectable transport. **Step 5:** Run (PASS). **Step 6:** Commit `feat: config validation, shared types, budgeted LLM client`.

### Task 3: Tracing

**Files:** Create `navigator/loop/trace.py`; Test `tests/test_trace.py`

**Interfaces:**
- Produces: `class Tracer: record(self, stage: int, inputs, outputs, tool_calls: list[dict], cost_usd: float) -> None`; `load_trace(run_dir: Path) -> list[StageTrace]`; `LLM.on_call` and `PastSearch` emit into the active tracer. Append-only JSONL at `run_dir/trace.jsonl`.

- [ ] **Step 1:** Tests `test_record_then_load_roundtrip`, `test_append_only_not_overwritten`, `test_llm_call_emits_trace_with_cost`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: stage tracing`.

### Task 4: Time-split search and future pool

**Files:** Create `navigator/search/cache.py`, `sources.py`, `timesplit.py`, `navigator/scoring/future_pool.py`; Test `tests/test_search.py`

**Interfaces:**
- Produces: `PastSearch.search(query: str, limit: int = 20) -> list[Paper]` returning only `published < T`. `FuturePool.build(topic: str, key_terms: list[str]) -> list[Paper]`: window `T <= published <= scoring_date`, fixed query set, capped at 500; lives in `navigator/scoring/` and is unreachable from agent code (runtime check, not only an import grep: calling it with the agent-process env flag `NAVIGATOR_AGENT=1` raises `ForbiddenInAgent`).
- Cache: SQLite keyed by `(source, query, window)`.

- [ ] **Step 1:** Tests `test_past_search_drops_papers_on_or_after_T`, `test_paper_dated_exactly_T_excluded_from_past_included_in_future`, `test_year_only_date_dropped_and_logged`, `test_missing_date_dropped_and_logged`, `test_arxiv_revised_after_T_uses_v1_date`, `test_cache_second_call_zero_network_calls` (assert count), `test_future_pool_raises_when_agent_flag_set`, `test_future_pool_capped_at_500`. **Step 2:** FAIL. **Step 3:** Implement sources behind a `Source` protocol with date filters sent to each API plus a post-retrieval re-check. **Step 4:** PASS. **Step 5:** Commit `feat: date-filtered cached search and future pool`.

### Task 5: Isolation (container, network deny, per-run snapshots)

**Files:** Create `navigator/isolation/container.py`, `navigator/isolation/snapshot.py`, `docker/arc.Dockerfile`, `docker/search_proxy.py`; Test `tests/test_isolation.py`

**Interfaces:**
- Produces: `snapshot_for(system: Literal["A","B","C"], topic: str, seed: int, run_dir: Path) -> Path` creating a fresh ARC working dir: A without lessons; B/C copy the frozen `navigator/lessons/dev_seed/` (read-only). `run_in_container(cmd: list[str], workdir: Path, env: dict[str, str], timeout_s: int) -> ExitInfo` with network limited to the search proxy and LLM hosts and only the keys passed in `env`.

- [ ] **Step 1:** Tests `test_snapshot_A_has_no_lessons`, `test_snapshot_B_copies_dev_seed_not_other_runs`, `test_two_snapshots_do_not_share_files`, `test_condition_A_config_equals_ARC_defaults_except_llm_and_search` (diff against ARC's example config), `test_container_blocks_arbitrary_host` (integration, skipped without Docker, real in CI/local). **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: run isolation`.

### Task 6a (inserted by controller ruling, 2026-11-21): LLM shim, free-tier limiter, tracer resume fix

Split from Task 6 because Task 6 absorbed deferrals from Tasks 3 and 5 and decision D21. Brief: see the SDD workspace task-6a-brief.md; summary: host-side OpenAI-compatible shim that enforces the model id and holds the keys (the ARC container has no LLM keys and no route to LLM hosts), a sliding-window token and request rate limiter for free tiers, and a Tracer fix so a resumed run never glues onto a truncated line. Task 6 below becomes Task 6b and depends on 6a.

### Task 6: ARC runner for stages 1-8

**Files:** Create `navigator/systems/arc_runner.py`, `navigator/config/{A,B,C}.yaml`, `patches/arc-date-filter.patch` (if needed per Task 1); Test `tests/test_arc_runner.py`

**Interfaces:**
- Consumes: `PastSearch`, `LLM`, `Tracer`, `snapshot_for`, `run_in_container`, `docs/arc-hooks.md`.
- Produces: `run_phase1(system, topic: str, seed: int, run_dir: Path) -> Phase1Result(gaps: list[Gap], retrieved: list[Paper])` running stages 1-8 only; checkpoints per stage so rerun resumes; `retrieved` is the papers actually retrieved by ARC (logged from the search proxy). C applies prompt overrides from `navigator/loop/overrides/`.

- [ ] **Step 1:** Tests with a stub ARC: `test_returns_at_most_10_gaps_ranked`, `test_fewer_than_10_not_padded`, `test_duplicate_and_empty_gaps_dropped_and_counted`, `test_resume_skips_completed_stages`, `test_retrieved_matches_proxy_log`, `test_A_lessons_off_B_on`, `test_stage_traces_written`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement per `arc-hooks.md`. **Step 4:** PASS.
- [ ] **Step 5:** One real dry-topic run with a $2 cap; record cost in `docs/cost-estimate.md`. Commit `feat: ARC phase-1 runner`.

### Task 7: Single-prompt baseline S

**Files:** Create `navigator/systems/single_prompt.py`; Test `tests/test_single_prompt.py`

**Interfaces:**
- Produces: `run_S(topic: str, papers: list[Paper], llm: LLM) -> list[Gap]` (one call, 10 gaps). `papers` is A's `Phase1Result.retrieved` for the same topic and seed, so S reads the same papers A actually saw.

- [ ] **Step 1:** Tests `test_parses_10_gaps`, `test_malformed_json_retries_once_then_raises`, `test_uses_only_given_papers`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: single-prompt baseline`.

### Task 8: Matcher

**Files:** Create `navigator/scoring/matcher.py`; Test `tests/test_matcher.py`, `tests/fixtures/specter_pinned.json`

**Interfaces:**
- Produces: `top_k_similar(gap: Gap, pool: list[Paper], k: int = 20) -> list[Paper]` using SPECTER v1 (allenai-specter at the pinned revision; originally SPECTER2, which needs the `adapters` package) (title + [SEP] + abstract), embeddings cached per paper id.

- [ ] **Step 1:** Tests `test_returns_k_most_similar_in_order` (fake embedder), `test_small_pool_returns_all`, `test_empty_pool_returns_empty`, `test_real_model_matches_pinned_fixture` (3 papers, pinned ranking). **Step 2:** FAIL. **Step 3:** Implement with injectable embedder. **Step 4:** PASS. **Step 5:** Commit `feat: matcher`.

### Task 9: Judge, metrics, null baselines

**Files:** Create `navigator/scoring/judge.py`, `metrics.py`, `null_baselines.py`, `judge_prompt.txt`; Test `tests/test_judge.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces: `judge_gap(gap, candidates: list[Paper], llm: LLM, mode: Literal["array","pair"] = "array") -> JudgeResult(scores: dict[str, int], best: int | None, ok: bool)`; candidates shuffled with a fixed seed; ints 1-10 only; malformed or out-of-range retried once then `ok=False, best=None`.
- Produces: `score_system(gaps_by_topic: dict[str, list[Gap]], pools: dict[str, list[Paper]], llm: LLM, threshold: int) -> dict[str, Scores]`; `false_gap_rate(gaps, past_search, llm) -> float`; `specificity(gaps, other_pools, llm) -> float` (budgeted: at most 3 other topics per gap, documented in `cost-estimate.md`); `null_gaps(topic: str, other_topic_gaps: list[Gap]) -> dict[str, list[Gap]]` returning `{"other_topic": ..., "restate_topic": ...}`.

- [ ] **Step 1:** Tests `test_scores_parsed_best_is_max`, `test_malformed_retries_once_then_not_ok`, `test_out_of_range_rejected`, `test_failed_gaps_counted_not_zero`, `test_hit_rate_boundary_at_threshold`, `test_null_baselines_built_from_other_topics`, `test_order_shuffle_deterministic`.
- [ ] **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: judge, metrics, null baselines`.

### Task 10: Statistics

**Files:** Create `navigator/scoring/stats.py`; Test `tests/test_stats.py`

**Interfaces:**
- Produces: `topic_means(scores_by_seed: dict[str, list[float]]) -> dict[str, float]`; `compare(a: dict[str, float], b: dict[str, float], n_boot: int = 10000, seed: int = 0) -> Comparison(diff, ci95, p_perm: float, n_topics: int, excluded: list[str])` using BCa bootstrap over topics and a paired permutation test (Wilcoxon is reported only when n >= 6).

- [ ] **Step 1:** Tests `test_known_diff_ci_excludes_zero`, `test_identical_inputs_ci_contains_zero`, `test_same_seed_same_ci`, `test_missing_topic_excluded`, `test_n_below_6_skips_wilcoxon`, `test_ties_handled`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: topic-level statistics`.

### Task 11: Leak guards

**Files:** Create `navigator/guards/leak_search.py`, `leak_quiz.py`, `known_later.json`, `quiz.json`; Test `tests/test_guards.py`

**Interfaces:**
- Produces: `check_search_leak(search: PastSearch, known_later: list[KnownPaper]) -> GuardResult`; `check_quiz_leak(llm, post_T_items: list[QuizItem], pre_T_items: list[QuizItem], max_post_correct: int) -> GuardResult`; `GuardResult(passed: bool, details: list[str])`; `run_all_guards(...)` raises `LeakDetected`; every test-run entry point calls it first.
- The 20 known-later papers and 20 post-T quiz items are each stored with source URL and publication date; a test checks every item's date is on or after T.

- [ ] **Step 1:** Tests `test_search_leak_detected`, `test_search_clean_passes`, `test_quiz_fails_when_too_many_post_T_correct`, `test_pre_T_control_included_in_details`, `test_all_listed_items_dated_after_T`, `test_run_all_guards_raises`. **Step 2:** FAIL. **Step 3:** Implement; fill JSON by hand with sources. **Step 4:** PASS. **Step 5:** Commit `feat: leak guards`.

### Task 12: Hand-labeling and judge validation (GATE)

**Files:** Create `navigator/labeling/make_pairs.py`, `cli.py`, `agreement.py`; Test `tests/test_agreement.py`

**Interfaces:**
- Produces: `make_pairs(system_outputs: dict[str, list[Gap]], pools, n=100, seed=0) -> list[Pair]` from dev topics, sampled from S, A and B outputs stratified by judge score; `cohens_kappa(a, b) -> float`; `fit_threshold(labels, judge_scores) -> int` writing `navigator/scoring/threshold.json` once and refusing to overwrite; `array_vs_pair_gap(labels, array_scores, pair_scores) -> float`; `count_positives(labels, threshold) -> int`.
- Gate: Tasks 17 and 14-16 do not run on test topics until the judge prompt, the array/pair mode and the threshold are frozen here.

- [ ] **Step 1:** Tests `test_kappa_perfect_is_1`, `test_kappa_chance_near_0`, `test_threshold_maximizes_agreement`, `test_threshold_file_not_overwritten`, `test_pairs_stratified_across_systems`, `test_positive_count_reported`. **Step 2:** FAIL. **Step 3:** Implement; CLI writes each labeler to a separate JSONL so labelers cannot see each other. **Step 4:** PASS. **Step 5:** Commit; then both labelers label 100 pairs, record kappa, positives, array-vs-pair difference, and freeze (manual).

### Task 12b (inserted by controller ruling, 2026-11-22): Topics and frozen split

Plan defect: no task created `navigator/topics/` (the 25 ARC-Bench ML topic area names and the frozen 10/10/5 `split.json`), although Global Constraints and Tasks 12 and 13 depend on it. Brief: see the SDD workspace task-12b-brief.md. Deliverables: topics.json (area names only), split.json plus split.lock, loader with `assert_split_frozen`, and docs/topics.md.

### Task 13: Stage evals and regression suite

**Files:** Create `navigator/loop/evals.py`, `regress.py`, `navigator/topics/key_papers.json`; Test `tests/test_evals.py`, `tests/test_regress.py`

**Interfaces:**
- Consumes: `load_trace`, `StageScores`.
- `key_papers.json`: per dev topic, 10 hand-picked landmark pre-T papers (ids), curated by the team.
- Produces: `eval_run(trace, gaps, key_papers: list[str], false_gap_flags: list[bool]) -> StageScores`; `improver_view(stage_scores, trace) -> str` (stage-level failures and trace text only; contains no judge scores); `add_failures(scores, run_dir, suite_dir) -> list[RegressionCase]`; `run_suite(suite_dir, run_fn) -> SuiteResult(passed: bool, failed: list[str])`.

- [ ] **Step 1:** Tests `test_screening_recall_computed`, `test_failure_becomes_case`, `test_suite_reports_failed_case`, `test_improver_view_contains_no_scores` (assert no score fields and no digits-as-score in output). **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: stage evals and regression suite`.

### Task 14: Noise measurement

**Files:** Create `navigator/loop/noise.py`; Test `tests/test_noise.py`

**Interfaces:**
- Produces: `dev_mean_se(repeat_means: list[float]) -> float` (standard error of the mean across at least 3 repeats; raises if fewer); `measure(system: str, topics: list[str], repeats: int = 3) -> float` runs the unchanged agent with `use_cache=False` and distinct seeds and writes `runs/noise.json`.

- [ ] **Step 1:** Tests `test_se_known_values`, `test_fewer_than_3_repeats_raises`, `test_measure_bypasses_llm_cache` (fake transport call count equals repeats x calls), `test_measure_uses_distinct_seeds`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: noise measurement`.

### Task 15: Improver and allowlist

**Files:** Create `navigator/loop/improver.py`, `allowlist.py`; Test `tests/test_allowlist.py`, `tests/test_improver.py`

**Interfaces:**
- Produces: `check_diff(diff: str, allowed: list[str]) -> None` raises `DisallowedChange` for paths outside the allowlist including `..`, absolute paths, symlinks and renames into protected paths; `propose_change(view: str, llm: LLM) -> Proposal(diff: str, rationale: str)` where one change means one file and one hunk; `lock_protected(workdir: Path) -> None` sets protected paths read-only in the improver's working copy.

- [ ] **Step 1:** Tests `test_blocks_scoring_dir`, `test_blocks_threshold_json`, `test_blocks_overfit_log`, `test_blocks_path_traversal`, `test_blocks_symlink_escape`, `test_blocks_rename_into_protected`, `test_allows_prompt_override`, `test_proposal_is_one_file_one_hunk`, `test_protected_files_not_writable_after_lock`, `test_improver_receives_only_improver_view`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: improver with enforced allowlist`.

### Task 16: Gate and loop orchestrator

**Files:** Create `navigator/loop/gate.py`, `orchestrate.py`; Test `tests/test_gate.py`

**Interfaces:**
- Produces: `decide(before: Scores, after: Scores, se: float, suite: SuiteResult, human: Literal["approve","veto"]) -> Decision`: keep only if `after.mean_match - before.mean_match > 2 * se`, false-gap rate and specificity not worse beyond `2 * se`, suite passed, human approved. `run_loop(rounds: int = 5, dry_run: bool = True) -> FrozenRound` orchestrates trace, eval, regress, propose, apply to a working copy, run dev topics (3 seeds), gate, ask the human (logged to `runs/vetoes.jsonl`), keep or revert; stops at 5 rounds or the total budget. Writes per-round dev scores and (via the report path only) test scores to `runs/overfit.jsonl`. Selects the final round by dev score only and writes `runs/frozen_round.json` before any test run.

- [ ] **Step 1:** Tests `test_gain_equal_to_2se_dropped`, `test_gain_just_above_2se_kept`, `test_secondary_worse_beyond_noise_dropped`, `test_failed_suite_dropped`, `test_veto_dropped_and_logged`, `test_stops_at_5_rounds`, `test_stops_on_budget`, `test_frozen_round_chosen_without_test_scores`, `test_improver_never_reads_overfit_log`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: keep/drop gate and loop`.

### Task 17: Reporting (H1 confirmatory, H3 exploratory)

**Files:** Create `navigator/report.py`; Test `tests/test_report.py`

**Interfaces:**
- Produces: `report(runs_dir: Path) -> str`: runs `run_all_guards` first; requires `frozen_round.json`; scores S, A, B, C and both null baselines on the 10 test topics; prints H1 (C vs A) as the confirmatory result, H3 (C vs B, A vs S) labeled exploratory, effect sizes, CIs, excluded topics, per-topic pool sizes, costs, dev/test divergence, judge-human agreement, kappa, positives, and the list of human vetoes counted as part of C. Only this script reads test-topic scores.

- [ ] **Step 1:** Tests `test_refuses_if_guards_fail`, `test_refuses_without_frozen_round`, `test_h1_labeled_confirmatory_h3_exploratory`, `test_excluded_topics_listed`, `test_vetoes_listed`, `test_null_baselines_present`. **Step 2:** FAIL. **Step 3:** Implement. **Step 4:** PASS. **Step 5:** Commit `feat: results report`. Then run the full phase-1 experiment.

### Task 18: Phase 2 integrity and full runs

**Files:** Create `navigator/integrity/citations.py`, `numbers.py`; Modify `navigator/systems/arc_runner.py` (add `run_full`); Test `tests/test_integrity.py`

**Interfaces:**
- Produces: `run_full(system: Literal["A","B","C"], topic, seed, run_dir) -> Path` (stages 1-23, same isolation, checkpoint/resume; run for A and C, and B if budget allows); `citation_failures(paper_tex: Path, source: Source) -> list[CitationFailure]` using an unfiltered `Source` (cited papers may postdate T); `unsupported_numbers(paper_tex, result_files) -> list[str]`; `integrity_failure_rate(...) -> float`; H2 via `compare` (exploratory).
- Phase 2 interface check: run directory layout, trace format and `Tracer` need no changes for `run_full` (asserted by a test).

- [ ] **Step 1:** Tests `test_nonexistent_citation_flagged`, `test_number_not_in_results_flagged`, `test_number_in_results_ok`, `test_rate_is_failures_over_claims`, `test_run_full_uses_phase1_run_dir_layout`. **Step 2:** FAIL. **Step 3:** Implement; "supports its sentence" check uses the judge LLM. **Step 4:** PASS. **Step 5:** Commit `feat: phase 2 integrity checks`.

---

## Self-review notes

- Reviewer findings addressed: pre-T quiz control (11), per-run isolation and network deny (5), improver information and frozen round (13, 15, 16), noise rule and cache bypass (14), seeds and stats (10), defined pool, null baselines, stratified labels and array-vs-pair check (4, 9, 12), task order with tracing before the runner (3 before 6), shared types (2), key papers (13), cost estimate and ARC go/no-go gate (1), read-only threshold and overfit log (12, 15, 16), stock A config test (5), better tests on cache, future pool, dates, boundaries.
- Still needs the team: USD budget values, Semantic Scholar key, Shaurya's progress, final T after the dry run.
- Not verified yet: Groq and Anthropic model ids, limits and pricing (checked in Task 1 Step 6 and Task 2 Step 1), and every ARC internal (Task 1 gate).
