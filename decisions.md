# Decisions

Format: ID, date, decision, why, alternatives considered, decided by. "Assistant call" means proposed by the assistant and not yet confirmed by the team. Add new entries at the bottom. Never delete an entry; mark it superseded and link the replacement.

## D1. Build on AutoResearchClaw, pinned as a submodule
- Date: 2026-11-21. Decided by: team (Utkarsh).
- Why: the proposal says condition A is stock ARC; a pinned copy keeps A credible and avoids weeks of rebuilding a pipeline.
- Alternatives: fork and edit ARC (A stops being stock); write our own pipeline (contradicts the proposal, costs weeks).

## D2. Full system, both phases, built from the start
- Date: 2026-11-21. Decided by: team (Utkarsh).
- Why: phase 1 (stages 1-8, gap-finding) and phase 2 (stages 1-23, integrity check) share interfaces; designing phase 2 in now avoids rework.

## D3. Agent LLM on Groq (open-source), judge on Claude
- Date: 2026-11-21. Decided by: team (Utkarsh), limited by available credits.
- Why: open-source models have old training cutoffs, which the study needs; Claude credits are scarce so they go to the judge only; different providers satisfy the proposal's rule.
- Status: exact model ids, cutoffs, limits and prices to be verified (Task 1 Step 6, Task 2 Step 1).

## D4. Execution mode: subagent-driven, always
- Date: 2026-11-21. Decided by: team (Utkarsh).
- Why: tasks depend on each other's interfaces and a leak or an improver loophole would quietly invalidate the study.

## D5. Working rules: no Claude attribution in commits or docs, no emojis
- Date: 2026-11-21. Decided by: team (Utkarsh).

## D6. Default T = 2025-08-01, configurable
- Date: 2026-11-21. Decided by: assistant call.
- Why: at least 12 months before the scoring date; leaves a long post-T window. To be revisited after the first dry run.

## D7. One judge call scores all 20 candidates (array mode), validated against per-pair scores
- Date: 2026-11-21. Decided by: assistant call.
- Why: cuts judge cost about 20 times, which matters with limited credits. Risk: candidates anchor each other. Mitigation: shuffled order, and Task 12 compares array vs per-pair scores on the labeled set; switch to per-pair if they differ materially.

## D8. Matcher is SPECTER2; no web UI; CLI and files only
- Date: 2026-11-21. Decided by: assistant call.

## D9. Noise rule: gain must exceed 2 times the standard error of the dev mean (at least 3 uncached repeats)
- Date: 2026-11-21. Decided by: assistant call after cold review. Supersedes the first draft "max absolute per-topic difference of two repeats".
- Why: the first rule mixed units (per-topic max vs mean gain), came from n=2, and a cached repeat would measure zero noise.

## D10. 3 seeds per topic; H1 is the only confirmatory test
- Date: 2026-11-21. Decided by: assistant call after cold review.
- Why: with a single seed, topic variance and run variance are confounded; three hypotheses on 10 topics need a stated primary.

## D11. Improver sees stage-level failures only, never judge scores; C evaluated at one frozen round chosen by dev score
- Date: 2026-11-21. Decided by: assistant call after cold review.
- Why: otherwise the improver can learn which gap text the judge likes, and picking a round by test score is test-set tuning.

## D12. Per-run isolation of lessons and caches; container with no network except the search proxy
- Date: 2026-11-21. Decided by: assistant call after cold review.
- Why: ARC's persistent lessons could carry information from dev to test topics, and ARC may have fetchers that bypass `PastSearch`.

## D13. Task 1 is a go/no-go gate on ARC feasibility
- Date: 2026-11-21. Decided by: assistant call after cold review.
- Why: the whole plan assumes ARC accepts a date-filtered search and can stop after stage 8; none of this is verified yet.

## D14. Stale agent model is not treated as a leak
- Date: 2026-11-21. Decided by: assistant call (disagreed with one cold-review point).
- Why: a model with an older cutoff that only reads pre-T papers is weaker, not contaminated. It lowers all hit rates, which the null baselines calibrate. A pre-T control was added to the quiz guard.

## Open
- USD budget caps (per run, per round, total).
- Semantic Scholar API key.
- Shaurya's progress on search layer and runner.
- Final T, after the dry run.

## D15. Pin ARC at be4ba47; run ARC in-process and monkeypatch search instead of patching ARC
- Date: 2026-11-21. Decided by: implementer call (Task 1).
- Why: all search imports in ARC are lazy (inside functions), so replacing `researchclaw.literature.search.search_papers*` at runtime covers stage 4, 8 and 23 callers with zero ARC file edits, keeping A stock. Fallback is a one-file patch of `literature/search.py`.
- Alternatives: patch ARC (A less stock); wrapper over stage functions.

## D16. Route ARC LLM calls through a local OpenAI-compatible shim that wraps our LLM class
- Date: 2026-11-21. Decided by: implementer call (Task 1).
- Why: ARC's cost tracker module is missing in this pin so its budget never fires; the shim gives caching, spend caps and tracing with no ARC patch. Needs `provider: openai`, `base_url` of the shim, empty `fallback_models`.

## D17. Top-10 gaps come from a frozen base prompt override of stage 8 plus our parser
- Date: 2026-11-21. Decided by: implementer call (Task 1).
- Why: stage 8 emits free-form hypotheses.md, not a ranked list. The format override is part of the protected base, not improver-editable (rule 3).

## D18. Agent model: llama-3.3-70b-versatile is deprecated on Groq (shutdown 2026-08-16); candidate gpt-oss-120b
- Date: 2026-11-21. Decided by: implementer call (flag only; team must confirm in Task 2).
- Why: Groq deprecations page lists the shutdown for free/developer tiers. gpt-oss-120b cutoff is June 2024, still more than 3 months before T=2025-08-01. Not applied to config yet.

## D19. Agent default is openai/gpt-oss-120b (Groq); LLM client design and placeholder budgets
- Date: 2026-11-21. Decided by: implementer call (Task 2), per controller ruling.
- Why: llama-3.3-70b-versatile is deprecated (D18). Id and price confirmed on Groq's model page; the June 2024 cutoff is from OpenAI's model card (Groq page omits it). Prices live in config per model. Budgets (1 / 30 / 100 USD per run / round / total) are placeholders from docs/cost-estimate.md, to be confirmed. scoring_date set to 2026-11-01. BudgetExceeded fires when spend is already at or above the cap before a call (a single call may overshoot once). Cache hits are free, bypass the cap, and are keyed on provider, model, system, user, seed. Live reachability of Groq/Anthropic is unverified (no keys).
- Alternatives: pre-estimate cost and refuse before the call (needs token counts we do not have).

## D20. SpendTracker enforces per-run, per-round and total caps; use_cache=False never touches the cache
- Date: 2026-11-21. Decided by: implementer call (Task 2 review fix, controller ruling).
- Why: one budget per LLM instance left config caps unenforced. A shared SpendTracker (navigator/llm.py) is charged by every completion; check runs before each call, widest scope first, and the BudgetExceeded message names the scope. new_run() resets run; new_round() resets run and round; total never resets. Config requires per_run <= per_round <= total. Noise repeats (rule 7) must not read or write the cache.
- Alternatives: one budget per LLM (rejected, caps unenforced).

## D21. Free API tiers for the study; throttle and resume instead of paying
- Date: 2026-11-21. Decided by: team (Utkarsh).
- Why: no paid budget. Consequence: Groq free-tier token limits are far below the planned load, so the LLM client needs a token-per-minute and token-per-day limiter and runs must pause and resume. Full scale (4 systems, 25 topics, 3 seeds, up to 5 rounds) may take days; any cut to topics or seeds is a design change and needs the team's approval.

## D22. Tracer design: buffered LLM and tool calls folded into record(); no judge fields
- Date: 2026-11-21. Decided by: implementer call (Task 3).
- Why: `Tracer.llm_hook(stage)` is passed as `LLM(on_call=...)`; calls and their cost buffer per stage and merge into the next `record(stage, ...)`, so cost_usd is caller cost plus LLM cost. PastSearch (Task 4) calls `emit_tool_call(stage, {...})`, routed to the tracer set by `with tracer.active():`, no-op otherwise. trace.jsonl is opened in append mode so a second Tracer on a run_dir never truncates. StageTrace has no score or judge fields (rule 3). Caller must not also pass LLM cost in cost_usd (double count).
- Alternatives: record() flushing LLM calls immediately as separate lines (more lines, harder to read per stage).

## D23. Time-split search design: raw-string dates, layer re-check, raw cache, runtime guard
- Date: 2026-11-21. Decided by: implementer call (Task 4), per controller rulings.
- Why: sources return dates as raw strings; navigator/search/timesplit.py is the only place that parses them, so year-only, month-only, missing and unparseable dates are dropped and logged (rule 10), and every paper is re-checked against the window even though the API got the filter (past: published < T, so a paper dated T is future; future: T <= published <= scoring_date). The SQLite cache stores raw pre-filter results keyed (source, query, window) and the re-check runs on cache hits too; a stored result fetched with a smaller limit does not serve a larger request. arXiv uses the Atom <published> field (v1 date), never <updated>. PastSearch refuses a window with lt > T. FuturePool.build raises ForbiddenInAgent when NAVIGATOR_AGENT=1; the pool query set is [topic, *key_terms], 100 per query per source, deduped, capped at 500 in discovery order. key_terms is plain term frequency (unigrams and bigrams) and may need tuning. Source errors propagate (no silent empty result that would trigger ARC's invented-papers fallback). Semantic Scholar parsing is covered only by the fake tests: the live keyless call returned 429 during the smoke run.
- Alternatives: cache filtered results (would bake a wrong filter into the cache); fail soft on source errors (hides outages).

## D24. Identity-key dedup before the window, FuturePool excludes pre-T copies, single guard choke point, retry
- Date: 2026-11-21. Decided by: implementer call (Task 4 review fixes), per controller rulings.
- Why: identity key = lowercased DOI (arXiv DOIs 10.48550/arxiv.X map to arxiv:X), else arXiv id without version, else normalised title. fetch() dedupes across sources before applying the window and keeps the earliest date, so a paper with a pre-T copy is never "future" because a later copy is dated after T. FuturePool.build also fetches the past window (lt:T, cached) for the same queries and excludes any identity seen there. The agent guard (env NAVIGATOR_AGENT in 1/true/yes) lives in sources.check_window, called by fetch() and every real source's search(): with the flag set only a pure window lt <= cutoff is allowed, where the cutoff is registered by PastSearch(T) in the process (so with no PastSearch registered everything is refused). Limit: the cutoff is process-global, last PastSearch wins. HTTP: up to 4 attempts on 429/5xx, exponential backoff, Retry-After honoured, total wait capped at 60 s, sleep injectable. Results are interleaved round-robin across sources before the limit.
- Alternatives: guard inside FuturePool only (bypassable by calling fetch or a source directly).

## D25. Process-wide agent cutoff is monotonic non-increasing
- Date: 2026-11-21. Decided by: implementer call (Task 4 re-review), per controller ruling.
- Why: sources.set_cutoff (called by PastSearch) keeps min(current, T) and logs a warning on a later value, so agent code cannot build PastSearch with a later T to widen the guard (amends D24 "last wins"). With NAVIGATOR_AGENT set and no cutoff registered every request is refused. _reset_cutoff_for_tests() is test-only and the only way to raise it; tests/conftest.py resets it and clears the env flag around each test.

## D26. Isolation: --internal network plus allowlist egress proxy, per-run snapshot dirs
- Date: 2026-11-21. Decided by: implementer call (Task 5), per controller rulings.
- Why: the ARC container is attached only to a Docker --internal network; docker/search_proxy.py (same image) is the only container also on a normal network. It serves GET /search through PastSearch (date filter and agent guard NAVIGATOR_AGENT=1 live in the proxy) and tunnels CONNECT only to api.groq.com and api.anthropic.com (exact host match, IP literals refused). Everything else is 403. The pure decision is is_allowed(host, path). Container: non-root, read-only rootfs plus /tmp tmpfs, cap-drop ALL, no-new-privileges, cpus and memory from config (container section), only the passed env keys via a 0600 env-file (host env never forwarded). snapshot_for makes <run_dir>/<system>__<topic>__seed<n>/ with empty evolution (A) or a copy of navigator/lessons/dev_seed/*.jsonl with timestamps re-stamped (B/C, defeats ARC's 90-day decay), an empty HOME, literature cache and experiment_memory, and arc_isolation.yaml (web_search and its scholar, crawl and pdf sub-switches off). navigator/config/A.yaml is the ARC example with only llm (Groq, no fallback models) and literature_search replaced.
- Known gaps: ARC's seminal-paper injection and the invented-candidates fallback have no config switch (runner, Task 6). The proxy serves search results as JSON; ARC's search monkeypatch that calls it is Task 6. Container path not exercised live (Docker daemon was down).
- Alternatives: iptables inside the container (needs NET_ADMIN, weaker); host-level proxy only (does not stop direct sockets).

## D27. Isolation review fixes: merged config, hashed snapshot dirs, hardened argv, LLM keys deferred
- Date: 2026-11-21. Decided by: controller rulings on the Task 5 review; implemented in the Task 5 fix pass.
- Why: build_arc_config(system, snapshot_dir) merges navigator/config/<system>.yaml (A.yaml until B/C exist) with the isolation overrides (web_search off) into <snap>/arc_config.yaml, the one config the container uses; web_search counts as part of "search". A.yaml itself differs from the ARC example only in llm and literature_search (named set, tested). Snapshot dirs are <system>__<slug>-<sha256[:8] of exact topic>__seed<n>; snapshot_for raises SnapshotExists and never deletes. The ARC container gets --dns 127.0.0.1 --dns-search ., --pids-limit (config), and --user <host uid>:<host gid> (non-root, bind mounts writable on Linux); argv is built by the pure arc_run_argv and unit-tested. .dockerignore keeps .env, runs, cache and dev_seed out of the image (A cannot read B/C lessons). The proxy is waited on before ARC starts. Contract for Task 6: ARC must be run with --output so that run_dir is /work (ARC reads lessons at run_dir/evolution), else B/C silently get no lessons.
- Deferred (I3, to Task 6): the ARC container must get NO LLM keys. Its base_url points at a host-side shim (D16) wrapping our LLM class, which enforces the model id and holds the keys (a per-host allowlist cannot stop a key holder calling post-T models). Until then run_in_container raises on env keys matching API_KEY, TOKEN or SECRET unless allow_secrets=True. The CONNECT tunnel to the LLM hosts stays for now and should be dropped when the shim lands.

## D28. LLM shim on the host, LLM CONNECT tunnel removed, free-tier limiter, tracer fragment truncation
- Date: 2026-11-21. Decided by: implementer call (Task 6a).
- Why: completes D16/D27. navigator/llm_shim.py (LLMShim, stdlib http.server in a thread) serves POST /v1/chat/completions (non-streaming) and GET /v1/models on the host, wrapping our LLM class, so keys, cache, spend caps, model allowlist and rate limits live host-side. It never reads the caller's Authorization header and logs nothing. A model outside allowed_models gets 403; BudgetExceeded gets 429 with error.type budget_exceeded; other provider errors 502. All system messages are joined as the system prompt; a single non-system turn is the user prompt, a multi-turn history is flattened into a "[role]" transcript; tag is "arc"; an int "seed" passes through. Container path: the ARC container holds no keys (secret-looking env keys always raise; allow_secrets removed) and its merged config (build_arc_config) sets llm.base_url http://search-proxy:8080/llm/v1, api_key "", fallback_models []. The proxy forwards /llm/v1/* to NAVIGATOR_SHIM_URL (http://host.docker.internal:<shim.port from config>, --add-host host-gateway) dropping caller headers, and now refuses every CONNECT (api.groq.com and api.anthropic.com removed from is_allowed).
- Rate limits: RateLimiter(tpm, tpd, rpm) is a locked sliding window (minute and day); acquire reserves an estimate (chars/4, clamped to the token limit so an oversized request waits for an empty window, never forever) and sleeps outside the lock; record replaces the oldest open reservation with actual tokens (shortcut under parallel calls, totals stay right). LLM calls acquire/record around each transport attempt; a failed attempt records 0 tokens but still counts as a request; cache hits never touch the limiter. Limits are per model in config (ModelSpec tpm/tpd/rpm, None means unlimited); agent set to 8000 TPM, 200000 TPD, 30 RPM from https://console.groq.com/docs/rate-limits read 2026-11-21. That page labels the table as Developer plan base limits and gives no separate Free plan figures, so these are placeholders until the account limits page is checked. RPD (1K) is not enforced. Judge has no limits set. One limiter should be shared by every LLM on the same Groq account (caller's job, RateLimiter.from_spec).
- Tracer: on construction, a non-empty trace.jsonl that does not end in a newline has its trailing fragment truncated (warning logged), so a resumed run never glues a record onto a half-written line.
- SpendTracker.charge is now locked because the shim serves requests in parallel; check-then-charge can still overshoot a cap by the calls in flight.
- Alternatives: keep the CONNECT tunnel with keys in the container (rejected in D27); shim returning 429 instead of blocking on a long rate-limit wait (simpler for ARC's timeout, but loses work; left for the runner in 6b).

## D29. Shim forwards generation params, reports real finish_reason, bypasses the LLM cache
- Date: 2026-11-21. Decided by: controller rulings on the Task 6a review; implemented by the implementer.
- Why: ARC sends max_tokens, temperature, stop and response_format (json_object) and checks finish_reason for truncation. LLM.complete takes params limited to those four keys; any other key raises ValueError. Params are part of the cache key, but an empty params dict keeps the old key so existing caches stay valid. Transports now take params and return finish_reason. Groq passes params through. Anthropic maps max_tokens, temperature and stop to stop_sequences and drops response_format, so JSON there relies on the prompt. stop_reason end_turn and stop_sequence map to stop, max_tokens maps to length. Completion.finish_reason defaults to "stop". The shim rejects tools, tool_choice, functions, n != 1 and stream with 400. It ignores other unknown fields and logs each one once at debug level. A 502 or 500 body is generic; provider text and tracebacks go to the host log only. The shim calls the LLM with use_cache=False, so an ARC retry of the same prompt gets a fresh sample. Duplicate spend across reruns is to be prevented by stage-level resume in 6b, not by the cache.
- Tracer amendment to D28: a final line without a newline that parses as JSON is kept and its newline appended; only a fragment that fails to parse is truncated.
- Alternatives: cache shim calls (rejected: ARC retries after a bad answer would get the same answer back).

## D30. ARC phase-1 runner: one container launch per stage, proxy log as the paper record, fail-closed leak check
- Date: 2026-11-22. Decided by: implementer call (Task 6b), per controller rulings.
- Why: navigator/systems/arc_runner.py run_phase1(system, topic, seed, run_dir) launches ARC once per stage 1-8 (`--from-stage X --to-stage X --auto-approve --skip-preflight --output /work`), so stage 9+ is never started and every completed stage is checkpointed in run_dir/checkpoint.json (atomic replace, outside the ARC mount). A rerun skips completed stages; a finished run returns run_dir/result.json without launching. The checkpoint records system/topic/seed and refuses a mismatch. Per-run spend is restored from the checkpoint so a resume cannot double the per_run cap.
- In-container hook (navigator/systems/arc_entry.py, wraps ARC's own CLI): search_papers, search_papers_multi_query (and the literature package re-export) call the proxy GET /search; load_seminal_papers returns []. sources and year_min are ignored (PastSearch decides), so retrieved equals what ARC got. The invented-candidates and placeholder fallbacks cannot be switched off without editing ARC, so after every stage the host checks that every stage-04 candidate (paper_id or id, with the same title) is in the proxy log and raises LeakRisk otherwise; that also catches seminal papers if the patch ever stops applying.
- `retrieved` is read only from run_dir/proxy/proxy.jsonl, written by the proxy (NAVIGATOR_PROXY_LOG, a mount outside /work) before it answers, deduped by id in first-seen order.
- Lessons: ARC appends lessons at the end of every launch. With one launch per stage that would leak a run's own lessons into its later stages, so the runner restores snap/evolution from run_dir/evolution_seed before every launch: A sees no lessons at any stage, B/C see exactly the frozen dev store.
- Prompts: every condition gets the frozen navigator/systems/prompts/base.yaml as prompts.custom_file. It overrides the hypothesis_synthesize sub-prompt (that reply is what stage 8 writes to hypotheses.md, not the hypothesis_gen stage prompt) to return a JSON array of at most 10 {rank, text}. Only C gets extra_prompts from navigator/loop/overrides/<stage_key>.md; an unknown stage key raises. C.yaml carries this under a navigator key that is stripped before ARC sees the config. B.yaml equals A.yaml.
- Gap parser: JSON (plain, fenced or bracketed) list or {"gaps": [...]}; sorted by the model's rank; empty and duplicate (case and whitespace normalised) texts dropped and counted in Phase1Result.n_dropped; cut to 10; re-ranked 1..n; never padded. On a parse failure one frozen reformatting call goes through the same LLM object the shim wraps (same budget and limiter); if that fails too the run records zero gaps and parse_ok False.
- Factory (navigator/systems/factory.py): one LLM, RateLimiter and SpendTracker per process; runs are one at a time (process lock, fixed shim port). Parallel runs would multiply free-tier load and need per-run shim ports; not supported.
- Alternatives: one ARC launch for stages 1-8 with ARC's --resume (no clean per-stage kill or trace boundary, lessons only at the end); filtering seminal papers afterwards (rejected: they would already have shaped stages 5-8).

## D31. Budget stop and rate-limit pause: shim flags, watchdog kill, 503 + Retry-After, sleep and relaunch
- Date: 2026-11-22. Decided by: implementer call (Task 6b), per controller rulings.
- Why: ARC sees only HTTP codes and keeps retrying a 429, so the runner must stop runs itself. LLMShim now sets budget_hit (threading.Event) on BudgetExceeded (still 429). RateLimiter.acquire(n, max_wait=) raises WaitTooLong(wait_s) instead of sleeping past max_wait, and nothing is reserved; LLM.complete(max_wait=) passes it through; the shim uses shim.max_wait_s (config, default 300 s, under ARC's 600 s timeout) and answers 503 with Retry-After (ceil seconds) and sets retry_after. A watchdog thread per launch polls the shim every poll_s and kills the container (docker rm -f nav-arc-<tag>, run_in_container now takes tag) on either flag. Budget: run_phase1 saves the checkpoint (completed stages, spend) and raises BudgetExceeded. Pause: the injectable sleep waits Retry-After and the stage is relaunched from the checkpoint, at most max_pauses (20) times; the killed attempt's LLM spend is kept in the trace and the tracker, not refunded. The tracker is also checked before every stage launch.
- Shim host stays 127.0.0.1 (macOS, Docker Desktop); on Linux set shim.host to the docker bridge gateway (documented in base.yaml, no auto-detection).
- Alternatives: let the shim block for the whole wait (ARC times out at 600 s and fails the stage); return 429 for waits (indistinguishable from a budget stop to ARC).

## D32. Task 6b review fixes: healthz probe, ARC fallback text yields zero gaps, any 503 relaunches, spend always checkpointed, stale-container sweep, empty lessons store refused
- Date: 2026-11-22. Decided by: controller rulings on the Task 6b review; implemented by the implementer.
- I0: the proxy has GET /healthz (no upstream call, no log line); run_in_container's readiness probe uses only container.READY_PATH = /healthz, so probe papers never reach `retrieved` or the traces.
- I1: stage-8 text that matches ARC's canned `_default_hypotheses` (vendor researchclaw/pipeline/_helpers.py:1591-1604, used at stage_impls/_synthesis.py:176,188,195) gives zero gaps with Phase1Result.status "fallback_used" and no repair call. A missing hypotheses.md gives status "missing", also no call. Phase1Result.status: ok | repaired | parse_failed | fallback_used | missing; parse_ok is True only for ok and repaired.
- I2: if the shim returned a 503 at any point during an attempt, the attempt is degraded whatever ARC's exit code: its stage dir is deleted and the stage relaunched (max_pauses cap). The stage dir is cleared before every attempt.
- I3: spend is written to the checkpoint (atomic replace) after every attempt and in a finally around every stage and the gap step, so a resume counts spend from failed, leaked, interrupted and budget-stopped attempts. result.json is written atomically and a finished run_dir still checks identity.
- I4: every container and network we start carries the label nav-run=<run label> (nav-<12 hex>), and container names stay unique per launch. run_phase1 binds the shim port first and raises ShimPortInUse if it is taken (then touches no container, as another live runner may own them). Holding the port, it removes every container and network labelled nav-run left by an earlier killed runner. In finally it removes this run's labelled containers. The docker CLI is injectable (docker=). A SIGKILL still leaves orphans until the next start sweeps them.
- Lessons: run_phase1 for B or C raises EmptyLessonsStore unless navigator/lessons/dev_seed/ holds a *.jsonl file or allow_empty_lessons=True (scripts/dry_run.py passes it and warns). A is unaffected.
- Minor items taken: stage-04/candidates.jsonl is required once stage 4 has run (LeakRisk if missing); hypothesis_gen and literature_collect removed from the override allowlist (ARC never renders them on our path); seed documented as naming the run only (not passed to ARC or the LLM).
- Not taken (Minor, left as is): no cap on total pause time across the 20 pauses; the watchdog kills once; calls finishing after a kill are charged but may be missing from the trace; a late handler can cause one spurious pause; parser rank strings and casefold; _run_stage parameter count; B/C yaml duplication.

## D33. Single-prompt baseline S (Task 7)
- Date: 2026-11-22. Decided by: controller rulings; implemented by the implementer.
- run_S(topic, papers, llm) makes one call (tag "S", json_object, temperature 0.7 fixed in code; config has no temperature) over A's actually retrieved papers: sorted by id, first 60 kept, abstracts cut to 1200 characters (max_papers, abstract_chars are keyword args). Any paper with published >= T (from base.yaml) raises LeakRisk before any call. Own frozen system prompt navigator/systems/prompts/single_prompt.txt (v1), no mention of ARC or the study. Parsing reuses arc_runner.parse_gaps; malformed output gets one repair call (arc_runner.REPAIR_SYSTEM, use_cache False), then GapParseError. No padding.
- Not taken: papers_for_topic (S reads A's retrieved papers); dropping late papers silently (raises instead, they are logged first).
- Cause for concern: T is read by loading base.yaml on each call unless cfg= is passed.

## D34. Matcher (Task 8)
- Date: 2026-11-22. Decided by: assistant call (controller spec), pending team confirmation.
- top_k_similar(gap, pool, k=20, *, embedder=None, cache_path=None) in navigator/scoring/matcher.py. Cosine descending, ties by paper id ascending; pool smaller than k returns all; empty pool returns []; empty gap text raises ValueError; papers with empty title and abstract are skipped and logged. Both top_k_similar and SpecterEmbedder.embed raise ForbiddenInAgent when NAVIGATOR_AGENT is truthy (reuses navigator.search.sources.in_agent).
- Model: sentence-transformers/allenai-specter (SPECTER v1, sentence-transformers native), revision 2c68eeca61259b2dd70c3f2628219f925df7031a, text "title [SEP] abstract". Not SPECTER2: allenai/specter2_base (rev 3447645e...) plus the proximity adapter in allenai/specter2 needs the `adapters` package, which is not installed and is not a sentence-transformers model. Switching later means changing MODEL_ID/REVISION; the cache is keyed by model+revision so it re-embeds safely.
- Cache: SQLite (runs/embed_cache.sqlite, override via cache_path or env NAVIGATOR_EMBED_CACHE), keyed by (paper id, model key, sha256 of embedded text) in table emb2, float32 vectors.
- Validity caveat: SPECTER is trained for paper-to-paper proximity. A gap statement is a short, claim-style text, not a title+abstract, so its embedding sits somewhat off-distribution and similarity scores are noisier than paper-to-paper ones. The matcher only shortlists the top 20; the judge decides hits.
- Cache key is (paper id, model key, sha256 of embedded text), so the earlier stale-text limit no longer applies. Matcher always L2-renormalises embedder output; zero or non-finite paper vectors are skipped and logged, a zero or non-finite gap vector raises ValueError; k < 1 raises; duplicate pool ids keep the first. Class is SpecterEmbedder.
- Alternatives: install `adapters` for true SPECTER2 (extra dependency, torch compatibility risk); a general-purpose embedder (not citation-trained).

## D35. Judge, metrics, null baselines (Task 9)
- Date: 2026-11-22. Decided by: controller rulings; wording and small calls are assistant calls, pending team confirmation.
- judge_gap(gap, candidates, llm, mode="array"|"pair") in navigator/scoring/judge.py returns JudgeResult(scores, best, ok, prompt_version, mode). Array mode (default) is one call per gap; pair mode one call per candidate (stops at the first candidate that fails twice, to save credits). Calls: tag "judge", temperature 0, use_cache=True, max_tokens 400 (array) / 30 (pair). The live Anthropic transport drops the LLM seed, so a seed-only retry would be the same request at temperature 0 (a no-op). Review fix I1 (controller ruling): the single retry appends a fixed line to the user message ("Your previous reply was not valid. Reply with the JSON object only, one integer 1-10 per candidate id, no other text.") and reshuffles with shuffle seed + 1, so it is a genuinely different request and cache key, still deterministic. No LLM seed is passed.
- Prompt: navigator/scoring/judge_prompt.txt, header "# judge_prompt v2" gives PROMPT_VERSION. Review fix I2 (v2): the gap is wrapped in <gap>...</gap> and clipped to 600 characters (warning logged when clipped), each candidate in <paper id="cN"><title>..</title><abstract>..</abstract></paper>; every "<" and ">" in inserted text (gap, titles, abstracts) is replaced by a space before the template tags are added (re-review ruling A: single-pass regex tag stripping was bypassable by nesting, e.g. "<</gap>/gap>"), so nothing can close, open or reassemble a tag; a gap that is blank or tags-only (has_content: on the clipped text only, i.e. stripped and cut to 600 characters, tag-like segments removed repeatedly, then cleaned; the clip bounds its quadratic worst case; computed once per gap, score_system uses judge_checked after its own check) is never sent: judge_gap returns ok=False with no call and a warning, and score_system counts it as failed (re-review ruling B). Known limit: a gap written wholly inside angle brackets, such as "<some gap>", counts as tags-only; the prompt says tag contents are data, never instructions, and instructions inside them are ignored. Integer 1-10 with anchors 1/4/7/10, JSON only, no rationale. It shows the gap and, per candidate, a local id (c1..cN), title and abstract clipped to 1200 characters. Real paper ids are not shown because arXiv ids encode the month (a date leak); no dates, no system, no cutoff, no study. Frozen after Task 12.
- Order: candidates sorted by id, then random.Random(seed).shuffle with seed = first 8 bytes of sha256(gap text, NUL, ids joined by NUL). Same gap and set gives the same order regardless of input order.
- Parsing: JSON object (one surrounding code fence tolerated), every local id exactly once (missing, extra or duplicate keys are malformed), values ints 1-10 (bool, float incl. 7.0, string, null rejected). Malformed after one retry gives ok=False, best=None, never 0. Empty candidate list: ok=True, best=None, no call.
- Scores (types.py): mean_match, hit_rate, false_gap_rate, specificity are Optional (None = not computed, never NaN); added excluded and excluded_reason. mean_match over ok gaps; hit_rate = hits / ok gaps (hit = best >= threshold); n_gaps counts all gaps, n_failed the not-ok ones. Topics with a pool under 20 papers are excluded with no LLM calls.
- false_gap_rate: per gap, PastSearch.search(gap text stripped, limit=100), matcher top 20, judge; false if best >= threshold; rate over ok gaps, None if none.
- specificity = 1 - share of gaps that hit against at least one of up to 3 other topics' future pools. Other topics: sorted names, skipping own_topic (required keyword argument, so the caller cannot count its own pool by mistake) and pools under 20 papers, first 3. Stops at the first hit per gap. Gaps with no ok comparison leave the denominator. Worst case 3 judge calls per gap (docs/cost-estimate.md).
- null_gaps(topic, other_topic_gaps): {"other_topic": first 10 gaps of the other list, "restate_topic": [Gap("Open problems in {topic}", 1)]}.
- All public entry points (judge_gap, render, score_system, false_gap_rate, specificity, null_gaps) raise ForbiddenInAgent when NAVIGATOR_AGENT is truthy.
- Not taken: hit_rate over all gaps (failed gaps would count as misses, mixing judge failures into the metric); NaN for missing values; showing real paper ids.
- Review fix I3 (controller ruling): Scores gains failure_share = n_failed / n_gaps and mean_match_penalized, a sensitivity analysis in which failed gaps, ok gaps with no candidates and missing gaps (fewer than expected_gaps=10, a score_system parameter) score 1, averaged over max(n_gaps, expected_gaps). The primary mean_match stays over ok gaps. Task 17's report must show the primary result, failure_share per system and the penalized sensitivity result side by side; H1 counts as robust only if the sign of C minus A agrees under both the primary and the penalized score.

## D36. Topic-level statistics (Task 10)
- Date: 2026-11-22. Decided by: controller rulings; wording and small calls are assistant calls, pending team confirmation.
- navigator/scoring/stats.py. topic_means(scores_by_seed) averages non-None seeds per topic; a topic with no usable seed is absent (never zero) and dropped_topics(...) returns those names sorted (chosen over a NamedTuple return to keep topic_means a plain dict).
- compare(a, b, n_boot=10000, seed=0) returns Comparison(diff, ci95, p_perm, n_topics, excluded, wilcoxon_p, effect_size_dz, ci_method). Common topics only; excluded = topics on one side only, sorted. Fewer than 2 common topics raises InsufficientTopics.
- CI: BCa bootstrap over topics (scipy.stats.bootstrap); percentile bootstrap when n < 3, all differences identical, or BCa is not finite; ci_method says which. Permutation test: two-sided sign flips, exact for n <= 16, else Monte Carlo with n_boot draws, p = (1 + hits) / (1 + n_boot). Wilcoxon only for n >= 6, None if scipy raises or returns NaN (scipy returns p = 1.0 for all-zero differences). effect_size_dz = mean / sd(ddof=1), None if sd is 0.
- robust_h1(primary, penalized) = primary.ci95[0] > 0 and penalized.diff > 0. H1 itself is judged on the primary CI lower bound; robustness adds sign agreement under the penalized mean (D35).
- All public entry points raise ForbiddenInAgent when NAVIGATOR_AGENT is truthy.
- Review fixes (I1, I2, M2, M3): topics whose value on either side is None, NaN or non-finite are excluded and merged (sorted) into `excluded`; fewer than 2 usable topics raises InsufficientTopics; _perm_p and _ci raise ValueError on non-finite input. Degenerate checks use a relative tolerance (spread or sd <= 1e-12 * max(1, |mean|) is zero), so numerically constant differences give dz None and a percentile CI. The Wilcoxon n >= 6 gate counts only non-zero differences (zeros dropped before the call). robust_h1 returns False if either comparison is None or its primary ci lower bound / penalized diff is not finite.

## D37. Leak guards (Task 11)
- Date: 2026-11-22. Decided by: controller spec; details are assistant calls, pending team confirmation.
- navigator/guards/: check_search_leak (title + 3 abstract-derived phrases per known post-T paper, 20 results each, match on normalised title, DOI or arXiv id; a source error FAILS the guard), check_quiz_leak (agent LLM, temperature 0, use_cache=False, max_tokens 1024 because the agent model reasons first; correct = any accepted keyword found case-insensitively on word boundaries, so "GAN" does not match "organization"), run_all_guards (raises LeakDetected with the details of every failing guard), require_guards (loads the JSON data; call first in every test-run entry point). All raise ForbiddenInAgent when NAVIGATOR_AGENT is truthy.
- Thresholds: post-T correct <= 2 of 20; pre-T control >= 5 of 10 correct, else the quiz is uninformative and the guard fails. Module constants and keyword arguments, not config fields. run_all_guards also fails if any known_later or post-T quiz item is dated before cfg.T (stale data after a T change).
- "Key phrases" are the first 3 abstract sentences cut to 12 words each (deterministic, no NLP dependency); KnownPaper gained an optional abstract field for this.
- Data: scripts/build_guard_data.py run once against the public arXiv API; raw Atom responses committed in scripts/guard_data_raw/. 20 papers = top 2 relevance hits for each of 10 subtopics within submittedDate 2025-10-01..2026-10-31 (T + 60 days to before 2026-11-01). Post-T quiz questions and keywords were written by hand from the saved abstracts; the 10 pre-T control items are well-known papers (all before 2024-01-01) whose ids and dates were fetched from the API (pre_T_control.xml), questions and keywords written from general knowledge. The team must spot check keywords by hand.
- Alternatives: LLM-generated questions (circular, not verifiable); exact-substring grading (false matches on short keywords).

## D38. Leak guard hardening (Task 11 review fixes)
- Date: 2026-11-22. Decided by: controller rulings.
- Search guard fails on an empty known_later and carries a positive control: navigator/guards/search_control.json (10 well-known pre-T arXiv papers, raw API response in scripts/guard_data_raw/search_control.xml); PastSearch must find >= 8 of 10 by title query, else "search returned nothing; guard uninformative". Live check 2026-11-22 with ArxivSource: 9/10 (Generative Adversarial Networks not in the top 20).
- Thresholds (max_post_correct 2, min_pre_correct 5, min_control_found 8) moved to base.yaml guards section; the loader, check_quiz_leak, check_search_leak and run_all_guards raise ValueError for weakening values (max_post_correct > 5, min_pre_correct < 1, min_control_found < 5).
- Data tests: no accepted keyword may occur in its own question; a generic-term stoplist is rejected as accepted keyword. Eight post-T questions rewritten around distinctive names or numbers. Build script now writes exactly the committed schema (tested offline against the raw files).

## D39. Hand labeling, judge validation and the freeze gate (Task 12)
- Date: 2026-11-22. Decided by: controller spec; small calls are assistant calls, pending team confirmation.
- Labeled pairs (navigator/labeling/make_pairs.py): dev topics only. If navigator/topics/split.json exists every topic must be in its "dev" list; until it exists, dev_topics must be passed explicitly. Systems S, A and B only; system C is refused (ValueError) because C is tuned on dev judge scores and its pairs would bias the threshold. Each candidate paper comes from the matcher's top-20 shortlist for its gap (what the judge sees). Strata = (system, judge score bin), bins 1-3, 4-6, 7-8, 9-10; strata are shuffled with the seed and drawn round-robin, giving equal quotas and redistributing any shortfall. Output order is shuffled; pair_id is an opaque hash. No cap on pairs per gap.
- Human positive: human score >= 7 (the "addresses the gap partially" anchor). With two labelers the human score of a pair is the mean of their two labels.
- Threshold fit: judge cut t in 1..10 (hit = judge >= t) maximising balanced accuracy (mean of sensitivity and specificity) against the human positive label; ties go to the higher t (conservative). Written once to navigator/scoring/threshold.json (threshold, human_positive_min, n_pairs, n_positives, balanced_accuracy, prompt_version, prompt_sha256, judge mode, model, provider, date); never overwritten. Balanced accuracy chosen over raw accuracy because positives are expected to be a minority.
- Pre-registered freeze rules (config judge_validation in base.yaml): ok_to_freeze only if human-human quadratic-weighted Cohen's kappa >= 0.6, positives >= 10 and judge-vs-mean-human Spearman >= 0.5. NaN (undefined) never passes. Judge-vs-human quadratic kappa (mean over the two labelers) is reported, not gated.
- Kappa: numpy, categories = union of observed values, quadratic weights on value distance; returns NaN when expected disagreement is 0 (both raters used one and the same category).
- Array vs pair mode: on the labeled pairs, recommend pair mode if mean |array - pair| > 1.0 or array-mode Spearman with humans is more than 0.1 below pair mode's.
- Freeze (navigator/scoring/freeze.py): navigator/scoring/frozen.json records prompt_version, sha256 of judge_prompt.txt, mode, threshold, model, provider, date; written once. score_system(require_frozen=True) by default calls assert_frozen_matches, which raises JudgeNotFrozen if the file is absent and FrozenMismatch if the prompt hash, the mode or the hit threshold differ (threshold check added beyond the spec, so the frozen threshold cannot be swapped either). Dev-time tests pass require_frozen=False. false_gap_rate and specificity are not gated yet.
- Labeling CLI: blind (gap, paper title, abstract and the judge's rubric lines only; no judge score, system, topic or pair id), a fixed shuffled order per labeler (seeded by the labeler name), append-only labels_<name>.jsonl next to the pairs file with fsync per label, resume by pair_id, never opens another labeler's file. Rubric lines are judge.RUBRIC, parsed from judge_prompt.txt itself, so they cannot drift. freeze subcommand refuses unless ok_to_freeze holds for the chosen mode, then fits the threshold and writes frozen.json.
- Review fixes (controller rulings I1-I6, M1, M2, M5, M6), 2026-11-22:
  - I1: validate and freeze refuse when the two labels files are the same path (resolved), have identical bytes, or carry the same labeler name; each labels file must hold exactly one labeler name. Label.score must be 1-10 on read.
  - I2: make-pairs writes pairs_blind.json (pair_id, gap_text, paper_title, paper_abstract) and pairs_key.json (salt; pair_id -> system, topic, paper_id, judge_score); pair_id = sha256(per-run random salt NUL output index)[:12]. Both are created exclusively (never overwritten). label accepts only a blind file (any other key is refused). Residual: whoever runs make-pairs can see the key.
  - I3: freeze requires --pair-scores and refuses array mode when array_vs_pair recommends pair mode (no override). frozen.json also stores the validation report, the rules and the sha256 of pairs_blind, pairs_key, both labels files and the pair scores.
  - I4: false_gap_rate and specificity take mode and require_frozen like score_system; all three default mode and threshold to the frozen values. require_frozen=False needs an explicit threshold (mode defaults to array).
  - I5: JudgeValidationConfig refuses human_positive_min < 7, min_human_kappa < 0.6, min_positives < 10, min_judge_spearman < 0.5; validate_judge applies the same validator to overrides.
  - I6: the judge contract hashes judge_prompt.txt and judge.py separately; scoring entry points check llm.spec.model and llm.spec.provider against the frozen ones (an llm without a spec never matches).
  - M1: at most 2 pairs per gap per score bin (seeded sample). M2: threshold.json and frozen.json are written through temp files and os.replace, with rollback, so the repo is never half-frozen. M5: labelers see judge_view text (gap 600 chars, abstract 1200 chars, angle brackets cleaned), the same function render uses. M6: validate names missing or unknown pair ids; a pair-scores subcommand builds the judge LLM from the config with a USD cap.

## D40. Topics: 25 ARC-Bench ML topics, manifest titles as area names, seeded stratified split (Task 12b)
- Date: 2026-11-22. Decided by: assistant call (team to confirm).
- Decision: area name = the ARC-Bench ML manifest `title` (ML01-ML25) unedited; nothing else from the manifests is stored in navigator/. Split 10/10/5 from seed 20261122, stratified over 5 hand-made ML subareas (docs/topics.md), frozen by sha256 in split.lock.
- Why: titles are the shortest official per-topic text; the topic sentences and syntheses name methods, datasets and metrics. The ARC repo had all 25 topics, so no Hugging Face fetch.
- Alternatives: rewrite titles into shorter areas (more invented text, harder to audit); plain shuffle (can leave a subarea out of test).
- Known limit: titles still name methods (for example "PC vs GES vs NOTEARS-linear"); they are ARC-Bench's own titles and not a later-paper hint, but the team may want shorter areas.

## D41. Area names rewritten as short generic subject areas; topics.json locked (Task 12b fix)
- Date: 2026-11-22. Decided by: controller ruling, wording by assistant call (team may revise the wording BEFORE topics.lock is committed to the final branch; after that a change needs a new decision).
- Decision: replaces D40's "manifest title as area". Each area is 3 to 8 words, names the subject only: no comparison framing, no method or dataset lists, no "synthetic". Old title -> new area table in docs/topics.md. topics.lock holds the sha256 of topics.json (assert_topics_frozen). Split, seed and split.lock unchanged.
- Why: titles carried the method list and the comparison, which is the benchmark's design written after T and could hint at what later mattered.
- Test heuristic limits: banned-word regex, 3-8 words, no comma/slash/paren/plus/"and"/"or"; cannot judge by meaning whether a single phrase still hints at a method.

## D42. Split adjustment: swap ML12 and ML21 (Task 12b review)
- Date: 2026-11-22. Decided by: controller ruling; wording and implementation by assistant call (team may revert the swap before anything depends on the split).
- Decision: ML12 "Unsupervised clustering algorithms" moves dev -> test, ML21 "Causal structure learning from data" moves test -> dev. Recorded under `adjustments` in split.json (seed unchanged); build_topics.make_split applies seed shuffle then the adjustments, so the rebuild test reproduces the file. split.lock recomputed. This is the only adjustment.
- Why: ML12 (dev) and ML05 "Dimensionality reduction for clustering" (test) were near-duplicate subjects, weakening test independence.
- Alternatives: leave as is (leak of subject between improver-visible dev and test); re-seed (breaks the recorded seed).

## D43. Stage evals, improver view, regression suite and proposed key papers (Task 13)
- Date: 2026-11-22. Decided by: controller rulings; small calls are assistant calls, pending team confirmation.
- StageScores: specific_rate is now `float | None` (None when no specificity flags were given); new `n_gaps: int = 0`; false_gap_rate is 0.0 for an empty gap list (n_gaps = 0 tells it apart), never NaN.
- Kept by stage 5 = a row of ARC's stage-05/shortlist.jsonl. arc_runner now copies those rows (paper_id, title, doi, arxiv_id only) into the stage-5 trace record as outputs["shortlist"], so evals read the trace alone (assistant call: eval_run gets only the trace). No stage-5 shortlist in the trace, or no key papers, raises EvalInputMissing. Matching by identity key (navigator.search.timesplit.identity): DOI (URL prefix and case stripped, arXiv DOI mapped to arxiv:), arXiv id without version, normalised title. Key papers are stored as doi:/arxiv: keys, so a kept row matches only by id (shortcut: a key paper kept under a different DOI, for example journal DOI vs arXiv id, counts as missed).
- eval_run consumes boolean per-gap flags built scoring-side; navigator/loop/evals.py and regress.py import nothing from navigator.scoring (static test).
- improver_view: dev topics only (test, dry and unknown raise ViewLeak). Shows per-stage tool-call counts and USD cost, missed key paper ids, false gaps with the pre-T paper title, and a specificity count. Recall and rates are never printed as numbers. Fail-closed check: after removing "USD x.xx" and doi:/arxiv: ids, any decimal number, percent, "n/10", the word "judge" or "score" followed by a number raises ViewLeak. Known cost: a gap text or pre-T title containing a decimal (for example "GPT-3.5") or the word "judge" makes the view raise; the caller must handle it.
- Regression cases: checks key_paper_kept (stage 5, input stage-04), gap_not_already_addressed and gap_specific (stage 8, input stage-07; assistant call); case_id = sha256(topic, check, target)[:12], so the same failure is never added twice. Stage input copied from the run's ARC snapshot (checkpoint.json "snapshot") to suite_dir/inputs/<case_id>/. add_failures takes an extra `generic_gaps` list for gap_specific cases and refuses failures that contradict the scores. run_suite records only the exception type name for a raising run_fn.
- Key papers: navigator/topics/key_papers.json is a script PROPOSAL (status "proposed", reviewed_by null), from OpenAlex title_and_abstract search on the dev area name, published before T, article or preprint, sorted by citations, top 10 with a DOI or arXiv id. load_key_papers raises KeyPapersNotReviewed unless status is "reviewed" or allow_proposed=True. The team must review and replace off-topic entries (several topics are poor, see the Task 13 report) before any real run.
- Alternatives: re-read shortlist.jsonl from the run dir in eval_run (eval_run would need run_dir); full-text OpenAlex search (off-topic, E-T13b).
- Review fixes (controller rulings I1-I3, M1, M2, M7, M9), 2026-11-22:
  - I1: improver_view and add_failures raise TopicMismatch unless every trace record's inputs["topic"] (and, for add_failures, checkpoint.json "topic") resolves (id or area name, via navigator/topics) to the given topic_id; an empty trace, a missing checkpoint or a record without a topic fails closed. arc_runner's stage-8 gap_parse and gap_repair records now carry inputs["topic"] too.
  - I2: load_key_papers returns the key_papers.json entries; a key paper is kept if any of its keys (key, doi, arxiv id without version, normalised title) equals any identity key of a kept row. Supersedes the D43 shortcut on single-key matching.
  - I3: caller text (gap texts, pre-T titles) is checked with the strict patterns before any stripping; only the module's own "cost USD x.xxxx" is allowed. Missed keys (view and regression targets) must be a real DOI (doi:10.NNNN/...) or arXiv id (new or old style, optional version), else ValueError; gap ranks must be ints.
  - M1: false gaps printed in rank order. M2: SuiteResult.details renamed details_scoring_side (not improver-visible); improver_view raises TypeError for anything but StageScores. M7: keyword renamed missed_keys (improver_view and add_failures). M9: an unreadable or corrupt case file counts as a failed case named by its file stem.

## D44. Noise estimator and seed-based cheaper estimator (Task 14)
- Date: 2026-11-22. Decided by: controller rulings.
- dev_mean_se = sample sd (ddof=1) / sqrt(n) over >= 3 full unchanged dev evaluations; fewer raises InsufficientRepeats, NaN/inf raises ValueError. gate_margin(k=2) = k * se.
- se_from_seed_means(per_seed_dev_means, seeds_per_evaluation) = sd / sqrt(seeds_per_evaluation). Valid because per-seed dev means are independent repeats of a one-seed evaluation and the gate's evaluation is their average. NOT valid if the gate averages a different number of seeds than the protocol used here, or if the seeds are not independent.
- measure() writes runs/noise.json atomically with the caller's meta recorded as `protocol`; identical meta resumes (returns the stored result), different meta raises NoiseProtocolMismatch unless overwrite=True; no partial measurements. load_noise(path, expected_meta) lets the gate refuse a file from another protocol. Zero variance logs a warning (suspect caching). Noise runs must go through the shim with use_cache=False (D29); the module only calls run_eval, so this is not enforced here, only tested with a fake transport.
