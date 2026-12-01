# Errors and fixes

Log every error that took more than a few minutes or that could recur. Newest at the bottom. Never delete an entry.

Entry format:

```
## E<n>. <short title>
- Date:
- Where: (file, command, task)
- Symptom: (exact message if short)
- Cause:
- Fix:
- Prevention:
```

## E1. Proposal artifact links not readable
- Date: 2026-11-21
- Where: reading the two claude.ai artifact links with the artifacts tool
- Symptom: `not found`
- Cause: the artifacts are private to another account or not shared with this session.
- Fix: used the exported PDFs and the pasted talking points instead.
- Prevention: export proposals to PDF or paste the text into the repo.

## E2. pdftotext could not open the proposal PDF
- Date: 2026-11-21
- Where: `pdftotext` on the Downloads PDF
- Symptom: `Couldn't open file`
- Cause: the filename contains `&` and an em dash; the path I typed used the wrong characters.
- Fix: listed the directory, then used the exact filename.
- Prevention: `ls` the directory and copy the real filename before reading.

## E3. GitHub MCP server failed to connect
- Date: 2026-11-21
- Where: session start, `plugin:github:github`
- Symptom: `400: Authorization header is badly formatted`
- Cause: the MCP connection has a malformed auth header.
- Fix: used the `gh` CLI via Bash instead.
- Prevention: re-authenticate the GitHub MCP plugin if it is needed.

## Known risks (not errors yet)
- Groq free-tier rate limits may cause 429s during ARC runs. Mitigation: backoff and per-stage resume (Tasks 2, 6).
- ARC internals are unverified. Task 1 is a go/no-go gate.
- LLM cache can make noise repeats identical (measured noise of zero). Mitigation: `use_cache=False` and distinct seeds (Task 14).

## E-T1. rtk output condensing hid grep results; auto-mode classifier rejected hook-rewritten Bash
- Symptom: grep output truncated to counts ("+25 more"), two Bash calls rejected because a hook rewrote them.
- Cause: global RTK output filter and rewrite hook.
- Fix: re-ran with narrower greps and sed ranges; retried the exact rewritten command once.
- Prevent: use `rtk grep -n` with tight patterns or `sed -n` ranges when line numbers matter.

## E-T4. Semantic Scholar keyless search returned 429 on the first call
- Symptom: scripts/smoke_sources.py got HTTP 429 from the Semantic Scholar graph API, so its live response parsing is unverified. arXiv and OpenAlex parsed correctly (v1 dates, full ISO dates).
- Cause: keyless requests share a heavily rate-limited pool.
- Fix: none applied; SemanticScholarSource uses a 5 s interval without a key. Set SEMANTIC_SCHOLAR_API_KEY (free) and re-run the smoke script; add retry-with-backoff if 429s persist in real runs.
- Prevent: treat S2 as optional; do not rely on it without a key.

## E-T5. Docker daemon not running; container path unverified
- Symptom: `docker info` fails to connect to ~/.docker/run/docker.sock.
- Cause: Docker Desktop not started (controller ruled not to start it).
- Fix: test_container_blocks_arbitrary_host skips with a reason when the daemon is down. Image build, network creation and proxy tunnelling were not run.
- Prevent: start Docker Desktop and run `uv run pytest tests/test_isolation.py -v`; the integration test must pass (not skip) before any real run.

## E-T6a. Hook-rewritten Bash rejected by the auto-mode classifier again (recurrence of E-T1)
- Symptom: a `cat` of several files was rejected because the rtk hook rewrote it to `rtk read`.
- Cause: same as E-T1.
- Fix: retried once with the exact rewritten command, as instructed.
- Prevent: use Read or `rtk read` directly for file reads.

## E-T6b. A RED test hung the shell instead of failing
- Symptom: the first RED run of the budget-stop test never returned and the command was moved to the background after 120 s.
- Cause: the stub ARC looped "call the shim until killed"; before the watchdog existed nothing killed it. macOS has no `timeout` command to bound the run.
- Fix: bounded the stub loop (100 iterations of a 20 ms wait), stopped the background task, re-ran only the new tests with `-k`.
- Prevent: stubs that wait for an external event must always have a bound, so a missing feature fails instead of hanging.

## E-T6b-2. A test hung in LLMShim.stop() on a shim that was never started
- Symptom: tests/test_arc_runner.py stalled at test_resume_refuses_other_identity and was moved to the background.
- Cause: run_phase1 created the shim, then a ValueError (checkpoint identity) was raised before shim.start(); the finally called shim.stop(), and ThreadingHTTPServer.shutdown() waits forever for a serve_forever loop that never ran.
- Fix: start the shim right after it binds, before anything that can raise.
- Prevent: pair every socketserver shutdown() with a serve_forever that has already started; run new thread-using tests with `pytest -v` in the background and read the last PASSED line to find a hang.

## E-T9. Hook-rewritten Bash rejected by the auto-mode classifier (recurrence of E-T1)
- Symptom: a multi-file cat/tail Bash call was rewritten by the rtk hook and the classifier returned no verdict.
- Fix: re-issued the exact rewritten command; it then ran.
- Prevent: keep reads narrow (sed -n ranges, single files) as E-T1 says.

## E-T12. Hook-rewritten Bash rejected by the auto-mode classifier (recurrence of E-T1)
- Symptom: a multi-file cat plus grep Bash call was rewritten by the rtk hook and the classifier returned no verdict.
- Fix: re-issued the exact rewritten command; it then ran.
- Prevent: keep reads narrow (sed -n ranges, single files) as E-T1 says.

## E-T12b. Two hand-computed test expectations were wrong
- Symptom: test_kappa_known_value and the third case of test_array_vs_pair_report_recommendation failed after implementation.
- Cause: the 2x2 kappa table had marginals that gave expected agreement 0.54 (kappa 0.348), not 0.5; the array/pair case had a mean absolute difference of 1.67, not under 1.
- Fix: used the textbook table (20/5/10/15, kappa 0.4) and a case with difference 0.67 and a lower array Spearman; the code was right.
- Prevent: compute expected values for statistical fixtures with a quick numeric check before writing the assertion.

## E-T13. Hook-rewritten Bash rejected by the auto-mode classifier (recurrence of E-T1)
- Symptom: a multi-file tail/grep/sed Bash call was rewritten by the rtk hook and the classifier returned no verdict.
- Fix: re-issued the exact rewritten command; it then ran.
- Prevent: keep reads narrow (sed -n ranges, single files) as E-T1 says.

## E-T13b. OpenAlex `search` sorted by citations returns off-topic classics; burst gives 429
- Date: 2026-11-22. Where: scripts/propose_key_papers.py (Task 13).
- Symptom: for "Feature scaling for nearest-neighbour classification" the top works were CERN detector papers and a microbiome study; the first run also wrote 17 MB of raw JSON. A rerun right after got 429 Too Many Requests on the ninth topic.
- Cause: `search=` is full-text (fulltext included), so with `sort=cited_by_count:desc` any huge-citation work mentioning the words wins. 429: plain httpx.get with no retry right after a burst.
- Fix: `filter=title_and_abstract.search:<area>` plus `select=` of the needed fields (1.5 MB raw); requests go through navigator.search.sources._get with RateLimiter(1.0), which retries 429/5xx with backoff.
- Prevent: never use OpenAlex `search=` with a citation sort for topic lists; always select fields; reuse _get for any API script.

## E-T15. git apply refuses a zero-context hunk in the middle of a file
- Symptom: a hand-written one-line C.yaml diff (`@@ -12 +12 @@`, no context lines) failed with "patch does not apply" although the old line matched.
- Cause: git apply only accepts hunks without context at the start or end of a file unless --unidiff-zero is given.
- Fix: test diffs carry one context line on each side; the improver prompt shows the C.yaml lines with one neighbour each side so proposals can do the same. --unidiff-zero is not used.
- Prevent: write test diffs with context, or generate them with `git diff --no-index`.

## E-T16b. Every real missed key paper made propose_change raise ViewLeak
- Date: 2026-11-22. Where: navigator/loop/improver.py _check_view (found wiring Task 16b).
- Symptom: a round whose view listed a missed key paper (`  - doi:10.1234/x`) was skipped as "proposal unusable"; ViewLeak on pattern `\d+\.\d+`.
- Cause: improver_view (Task 13) prints missed key ids, whose DOI prefix (10.NNNN) and arXiv ids (2101.00001) are decimals; the defence-in-depth re-check in _check_view (Task 15) stripped only the "cost USD" decimal. Unit tests of each task never put a missed key into the view they passed to propose_change.
- Fix: _check_view skips a line only if it is exactly "  - <doi:/arxiv: id>" (the same id regex improver_view validates with); any other text on the line is still checked. Test test_view_with_missed_doi_and_arxiv_keys_is_accepted.
- Prevent: test the producer and the consumer of a leak-checked text together (the orchestrator tests now do).

## E-T17a. Production names starting with test_/Test get collected by pytest
- Symptom: none hit, avoided by design: navigator.experiment defines `test_topics()` and `TestEvalAlreadyRun`, and the brief mandates those names. Imported by name into a test module, pytest would collect and call the function and try to collect the class.
- Cause: pytest collects any `test_*` function and `Test*` class in a test module's namespace, imported or not.
- Fix: both carry `__test__ = False`, and tests/test_experiment.py imports the module (`import navigator.experiment as ex`), never the names. Also hit the E-T1 hook rewrite once (retried the exact rewritten command).
- Prevent: never `from module import test_x` in tests; mark production test_* names with `__test__ = False`.

## E-T20. Full suite showed 59 transient failures while another session committed to the same branch
- Symptom: during Task 20 one full run had 59 failures in tests/test_devbaseline.py (test_cli_refusals_exit_2_without_traceback), a test that did not exist in the tree I had read; the next run passed (979).
- Cause: a concurrent Task 19 review-fix session was editing and committing (ca973bd, 981e46f) on build/phase1 while the suite ran.
- Fix: none needed; re-ran the suite after the other commits landed, checked `git status` and staged only Task 20 files by name.
- Prevent: before committing, check `git log` and `git status` for foreign commits or edits; never `git add -A` on a shared branch. Also recurred: E-T1 (a hook-rewritten Bash call rejected once; retried with the exact rewritten command).

## E-L1. First live Docker build failed: ARC wheel build rejects duplicate files
- Date: 2026-11-25. Where: runbook step 2, `docker build -f docker/arc.Dockerfile` (first live run).
- Symptom: `ValueError: A second file is being added to the wheel archive at the same path: researchclaw/templates/styles/iclr_2025/iclr2025_conference.bst` (hatch force-include).
- Cause: vendored ARC's pyproject force-includes `researchclaw/templates/styles`, which the wheel already contains; current hatchling refuses duplicates. Not our .dockerignore.
- Fix: Dockerfile installs `hatchling==1.26.3` first and runs `pip install --no-build-isolation` on ARC. vendor/ untouched.
- Prevent: the image is built from a floating hatchling otherwise; keep the pin until ARC drops the force-include.

## E-L2. First live ARC dry run: stage 4 produced placeholder papers although the proxy answered
- Date: 2026-11-25. Where: `scripts/dry_run.py --system A` (agent qwen3:8b via Ollama), run dir runs/dry/20261125T102217Z.
- Symptom: stages 1-3 completed live; stage 4 wrote `[Placeholder] Study N` candidates and `search_meta.json` with `real_search: false`, `bibtex_entries: 0`; check_no_leak raised LeakRisk "stage-04 candidate 'candidate-1' did not come through the search proxy". The proxy log has 4 entries with real OpenAlex papers, so ARC queried our proxy but did not use the answers.
- Resolution (Task 23; cause INFERRED, evidence instrumented): ARC's stage 4 calls search_papers_multi_query once; our patch looped the queries and let the first failing one raise. ARC wraps the whole search in one try/except and on any exception drops every paper it had and falls back to placeholders (`real_search: false`). The proxy cache of that run shows the 5th query ("language models") had an OpenAlex answer but no arXiv entry, and the stage took 65 s (arXiv backoff): a source error became a proxy 502, which raised in the patch. The shape, field names and patch install were fine (the 4 earlier queries parsed). The failing request itself was not captured (containers were gone), so this is inferred from the cache and timing; the live re-run no longer reproduces it because the queries are now cached.
- Fix: arc_entry's search_papers_multi_query skips a failed query (OSError, logged to stderr) and keeps the other queries' papers; it still raises when every query failed, so ARC never gets a silent empty result. Test test_entry_multi_query_survives_one_failed_query_but_not_all. Image rebuilt (the patch is baked in). Live proof: stage 4 resumed on the same run dir gave real_search true, 261 candidates, check_no_leak passed, stage 5 not launched.
- Evidence now captured (fix round 1): the proxy writes a row to proxy.jsonl for every failed query (q, source, status, error, ts); the patch writes every skip to search_skips.jsonl in the run dir; skips show in the trace (stage 4 outputs.skipped_queries), Phase1Result/SystemOutput (skipped_queries, degraded_retrieval), the gap unit JSON, the report (red flag) and the dev baseline DONE.json (degraded_units). The patch skips only 5xx, timeouts and connection errors (never a 403 deny) and raises when fewer than ceil(n/2) queries succeed. Keep this item open until one live run records a real skip.
- Prevent: any patch of an ARC call that ARC wraps in one broad try/except must degrade per item, not per call; test patches with a fake that fails one item.
- Also fixed on the way: scripts/dry_run.py required GROQ_API_KEY even for the ollama provider (now only for groq).
- Prevent: arc-hooks.md was verified by reading code only; this is the first live evidence the hook is wrong.

## E-L3. Second live ARC dry run: ARC had no LLM and silently wrote placeholder output
- Date: 2026-11-25. Where: `scripts/dry_run.py --cap 2.0 --system A`, run dir runs/dry/20261125T104020Z (Docker + Ollama qwen3:8b).
- Symptom: rc 0 after 49 s, `gaps: 0 (status fallback_used)`. Stages 1-3 and 5-7 took 0.04 s each, stage-07/synthesis.md was ARC's canned text ("Limited consistency across benchmark protocols"), Ollama saw zero /api/chat requests, the shim was never called.
- Cause (read from vendor code): our ARC config had `llm.api_key: ''` (isolation/snapshot.py ARC_LLM) and the container env has no GROQ_API_KEY. researchclaw/pipeline/executor.py:643-646 builds the client with `LLMClient.from_rc_config` and keeps it only `if candidate.config.base_url and candidate.config.api_key`; otherwise `llm = None`. Every stage impl has an `if llm is not None: ... else: <canned text>` branch (e.g. stage_impls/_synthesis.py:~58-87). Stage 4 does not use the LLM, which is why search looked fine.
- Fix: ARC_LLM.api_key is now the public placeholder `placeholder-no-secret` (the shim never reads Authorization; the proxy drops it; no host env var enters the container). New fail-closed check in arc_runner._run_stage: LLMShim counts completed chat calls (n_ok); a stage in LLM_STAGES (1,2,3,5,6,7,8) that ends with zero new shim calls raises ArcNoLLM (never a result).
- Prevent: never leave an ARC credential empty; a stage that should prompt a model and made no shim call is a hard error. Tests: tests/test_arc_runner.py (E-L3), tests/test_isolation.py.

## E-L4. Third live dry run: stage 4 lost its search quorum, ARC wrote LLM-invented candidates, 20 minutes spent
- Date: 2026-11-25. Where: `scripts/dry_run.py --system A`, run dir runs/dry/20261125T111612Z.
- Symptom: stage 4 took 1240 s, `search_meta.json` real_search false, 8 invented candidates (ids '1'..'8', fake urls); check_no_leak raised LeakRisk. The proxy had answered 11 queries (40 papers each) and then OpenAlex returned 429 for the rest.
- Cause (read from proxy.jsonl and search_skips.jsonl): ARC issued 30 queries (the "17" first reported was wrong; the proxy log has 30 rows), 19 failed. 11 < ceil(30/2)=15, so the Task 23/24 patch raised by design. ARC's stage 4 wraps the search in one broad try/except and on any exception falls back to LLM-invented candidates. So the skip path worked; the quorum rule worked; the gap was that (1) the patch kept issuing queries (about 60 s of 429 backoff each) long after the quorum was lost, and (2) the run ended in an opaque LeakRisk about candidate '1'.
- Fix: arc_entry stops at the first failure that makes the quorum impossible (more than n - ceil(n/2) failures), writes search_aborted.json next to the skip log, and re-raises; the host (arc_runner.check_search_quorum, before check_no_leak) raises SearchAborted (a LeakRisk) naming failed/total. check_no_leak unchanged. Tests in tests/test_arc_runner.py.
- Prevent: the OpenAlex 429 cost (up to 60 s per failed query, shared limiter) is not bounded further: lowering it would change which papers are returned. Recommendation: rerun later, or set an OpenAlex key through the proxy env if the team approves; a cached run resumes with the good queries free.
- Fix round 1: the marker is deleted before every container launch (a resume no longer inherits it), written atomically, and an unreadable marker still counts as aborted. SearchAborted is a RuntimeError sibling, NOT a LeakRisk and NOT an ArcStageFailed (devbaseline harvest would otherwise record the unit as done): the loop records a stopped round (no leak_events.jsonl), regress propagates it, the CLIs exit 3 with a resume message; scripts/dry_run.py gained --resume RUN_DIR (runs/dry only).

## E-L5. Dry run blocked: OpenAlex keyless daily budget exhausted (429), whole queries fail although arXiv answers
- Symptom: six resume attempts over 3.5 h of runs/dry/20261125T111612Z all ended in SearchAborted; proxy.jsonl had 230 rows, 131 OpenAlex 429 and 99 ok. arXiv and Semantic Scholar answered 200.
- Cause: keyless OpenAlex shares one free daily budget ($0.10 per IP). The proxy queries OpenAlex and arXiv for every query, and a failure of either fails the whole query (502), so the stage-4 quorum is lost.
- Fix (plumbing only, D-T26): the optional NAVIGATOR_SEARCH_SOURCES proxy env, set only by `scripts/dry_run.py --sources arxiv`; the run is marked nondefault_sources and flagged in the manifest and report.
- Recommendation: a free OpenAlex API key (own $1/day budget) from the user; it needs the user's email, so only the user can create it. Until then, production-default runs stay blocked while the budget is exhausted.
- Prevent: never treat a reduced-source run as a clean run; do not use one for dev baseline, loop or test experiments.

### E-L5 resolution note (Task 27, 2026-11-25)
- Fix: `OpenAlexSource` uses `OPENALEX_API_KEY` from the host environment (an explicit `api_key` argument wins; unset or empty = keyless as before). OpenAlex documents only the `api_key` query parameter (no header), so the URL carries the key and every place that records a URL or error text goes through `sources.redact()`: `_get` re-raises transport and HTTP-status errors with a redacted message, and a logging filter on `httpx` and `httpcore` redacts the INFO request line. That covers proxy.jsonl error rows, the 502 body to ARC, search_skips.jsonl and stage logs, since all of them are built from the exception text.
- Proxy: `run_in_container` adds `-e OPENALEX_API_KEY` (by name, no value) to the search-proxy container only and hands the value to the docker CLI environment; ARC gets nothing (`arc_env` unchanged, secret-named env keys still refused).
- Not a cache input: the cache key stays (source, query, window), so keyed and keyless runs share cached results. The scientific config hash and protocol.json do not read the key.
- Prevent: any new source that takes a key in a URL must add its name to `_SECRET_ENV` in sources.py and a sentinel test in tests/test_openalex_key.py.

### E-L6 resolution note (Task 28, 2026-11-26)
- Symptom with a key: the guard still stopped on 429 for Semantic Scholar although SEMANTIC_SCHOLAR_API_KEY was loaded.
- Cause: the key grants 1 request per second cumulative over all endpoints, but every SemanticScholarSource built its own RateLimiter(1.1), so the guard, future pool and key-paper lookups added up past the quota; the 1.1 s margin was thin, retry backoff started at 1 s, and Retry-After was capped only by the 60 s total.
- Fix: one process-wide limiter per (source kind, key present) via `shared_limiter` in navigator/search/sources.py, interval 1.5 s keyed (5 s keyless); retries back off 2, 4, 8 s and honour Retry-After capped at 30 s; fail-closed behaviour after 4 attempts unchanged. The S2 key is registered with `redact()` (min length 12, as OpenAlex) so an x-api-key value cannot reach a log or exception text. Result semantics and cache keys unchanged.
- Prevent: a new keyed source gets its limiter from `shared_limiter`, never per instance; tests in tests/test_s2_limit.py.

## E-L7. Stage 5 failed with OllamaUnavailable when the laptop was under memory pressure
- Date: 2026-11-25. Where: live dry run, ARC stage 5 (literature screen, about 27K actual prompt tokens, up to 4096 reply tokens), agent qwen3:8b.
- Symptom: `stage 5: upstream_error OllamaUnavailable`; the Ollama log shows a request ending 500 after exactly 15m0s (our ollama.timeout_s 900), then a retry returning 200 after 10m10s at 6.6 tok/s.
- Cause: the machine was in use (12 percent memory free, large swap), so generation ran at about 4.5-6.6 tok/s instead of 15-18 and one call exceeded 900 s. ARC retried; the stage still failed. (Tail of this line restored from a truncated copy after an accidental overwrite in Task 28.)
- Fix: ollama.timeout_s raised to 3000 (operational key, not part of the protocol hash; local base.yaml edit, not committed). Keep the machine idle for local runs.
- Prevent: wall-clock expectations in docs/cost-estimate.md assume an idle machine; add a note.

## E-L8. Docker Desktop lists the ARC image but `docker image inspect <name>` says "No such image"
- Date: 2026-11-26 (also seen 2026-11-25 09:39). Where: devbaseline build-lessons, navigator/isolation/container.py arc_image_id, right after Docker Desktop was restarted.
- Symptom: ImageUnavailable "docker image inspect navigator-arc:latest failed: No such image", while `docker images` lists navigator-arc:latest and inspect by image id works.
- Cause: containerd image-store name lookup out of step after a daemon restart (Docker Desktop, overlayfs snapshotter); not our code. It cleared by itself after some minutes once, not the second time.
- Fix: `docker tag <image id> navigator-arc:latest` (re-applies our own tag to the same id; image unchanged).
- Prevent: after starting Docker Desktop run `docker image inspect navigator-arc:latest` and re-tag if it fails; a retry/wait in arc_image_id is a possible follow-up.

### E-L8 follow-up (Task 28, 2026-11-26)
- `arc_image_id` now retries `docker image inspect` 3 times 5 s apart, then falls back to `docker images -q --no-trunc <image>` for the same id; it still raises ImageUnavailable (fail closed) when all four calls fail. The manual re-tag remains the fix if the lookup stays broken. Tests: tests/test_s2_limit.py.

## E-L9. A relative --runs-dir breaks the container mounts
- Date: 2026-11-26. Where: `devbaseline build-lessons --runs-dir runs/harvest-dry-1125` (relative path).
- Symptom: `docker: Error response from daemon: create runs/.../search_cache: includes invalid characters for a local volume name ... If you intended to pass a host directory, use absolute path`.
- Cause: the runs dir is passed to `docker run -v` unresolved; Docker reads a relative left-hand side as a named volume.
- Fix: pass an absolute --runs-dir.
- Prevent (follow-up, not done): the devbaseline/experiment/loop CLIs should resolve --runs-dir to an absolute path (Path.resolve) before use.

## E-L10 (2026-11-29): the Claude judge crashed on its first live call, TypeError on temperature
Symptom: `TypeError: Messages.create() got an unexpected keyword argument 'temperature'` from navigator/llm.py default_transport during the first live scoring run (dry baseline, 1 topic). Cause: the installed anthropic SDK (2.12.0) has no temperature parameter; the transport forwarded the judge's temperature 0. The judge had only run against fakes. Fix (aaa4444): the Anthropic path no longer sends temperature, with a test. Consequence: judge determinism rests on the LLM cache, not on sampling; judge.py is hashed by freeze.py so its docstring still says temperature 0. Prevention: run every external transport once live before relying on fakes; this run was that check.

## E-L11 (2026-11-30): SPECTER embedding ran out of GPU memory during dev-baseline scoring
Symptom: `torch.OutOfMemoryError: MPS command buffer execution failed: Insufficient Memory` from navigator/scoring/matcher.py when embedding a topic's 500-paper pool; the retry wrapper hit the same crash 15 times (about 5 minutes apart). Cause: one large encode call on MPS while Ollama held the local model in memory on a 16 GB machine. Fix (25fca8c): encode in batches of 8, retry a batch once after emptying the MPS cache, then move the model to CPU for the rest of the run; embeddings are cached on disk so progress is kept. Also: the leak quiz guard needs Ollama, so Ollama cannot simply be stopped before scoring; run it with OLLAMA_KEEP_ALIVE=20s so its model unloads after the guards. Prevention: after the generation phase, scoring is the memory-heavy phase; the retry wrapper should stop after 3 identical failures instead of 25. matcher.py is hashed by freeze.py, so this edit must precede the judge freeze (it does). Minor, parked: embed([]) returns shape (0,0), unreachable from the only caller.

## E-L12 (2026-12-01): the Claude judge returned empty or truncated replies because hidden thinking used the token budget
Symptom: 6 of 100 pair-mode judge calls failed; 25 of 578 dev-baseline gaps had an empty judge result; the LLM cache holds 106 empty and 149 length-truncated entries. Cause: claude-haiku-5-5 emits a `thinking` block by default; with the judge's small max_tokens (pair 30, array 400) the thinking consumed the budget, leaving empty text (stop_reason max_tokens) or cut-off JSON. Fix: navigator/llm.py always sends `thinking={"type": "disabled"}` on the Anthropic path; the cache key and judge.py are unchanged. Verified by hand: max_tokens=30 with thinking disabled returns `{"c1": 6}`, end_turn. Test: tests/test_llm.py. Prevention: cache entries with empty text or finish_reason length written before this fix are stale and must be purged (controller does this) before any rescoring. Not done: an empty-text max_tokens reply from Anthropic is still returned and cached rather than raising EmptyCompletion, because judge.py has no handler for it and would abort the run.
