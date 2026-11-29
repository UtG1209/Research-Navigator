# ARC hook points (verified by reading source)

ARC pin: `vendor/AutoResearchClaw` at `be4ba4755bf1b52220f25e13b2293b5956590070` (commit date 2026-08-19). All paths below are relative to `vendor/AutoResearchClaw/researchclaw/`. Nothing was executed; this is a static read.

## Gate result

PASS, with three caveats that later tasks must handle (see "Caveats"). Questions (1)-(3) need zero edits to ARC files if we run ARC in-process and monkeypatch; a one-file patch of `literature/search.py` is the fallback. The ranked top-10 list is not an ARC output and must be produced by a fixed prompt override plus our own parser (or an extra step of ours).

## (1) Can the literature stage use an injected search backend? YES

- Stage 4 (`LITERATURE_COLLECT`) imports lazily inside the function: `pipeline/stage_impls/_literature.py:405-408` (`from researchclaw.literature.search import search_papers_multi_query`) and calls it at `:430-440`.
- `search_papers_multi_query` (`literature/search.py:246-286`) loops `search_papers` (`:104-243`), which hardcodes three network clients: `search_openalex` (`:164`), `search_semantic_scholar` (`:177`), `search_arxiv` (`:193`). No backend parameter exists.
- Other callers also import lazily at call time, so one module-attribute patch covers them: stage 8 novelty check (`literature/novelty.py:230-239`, called from `pipeline/stage_impls/_synthesis.py:237-246`), citation verification (`literature/verify.py:605`), stages 21-23 (`pipeline/stage_impls/_review_publish.py:1380,1404`), trends (`literature/trends.py:27`).
- Chosen hook: in our runner process, before `execute_pipeline`, set `researchclaw.literature.search.search_papers` and `search_papers_multi_query` to functions that call `PastSearch`. Because every import is inside a function body, the patched attribute is what gets used. This edits no ARC file. Fallback if lazy imports change on a re-pin: patch only `literature/search.py` (one file).
- Return type is `literature/models.py:33-51` `Paper` with `year: int` only (no full date). Our `PastSearch` does the date filter itself (rule 10) and maps results to `Paper(year=...)`.
- Only date control inside ARC is `year_min` (lower bound, year granularity): `_literature.py:219,249,398,434`, default 2020. There is no upper bound, so ARC itself cannot enforce "before T". Our layer must.

## (2) Stage selection; can a run stop after stage 8? YES, natively

- 23 stages as `IntEnum`: `pipeline/stages.py:25-62`; `HYPOTHESIS_GEN = 8` at `:46`.
- `execute_pipeline(..., from_stage, to_stage, auto_approve_gates, stop_on_gate, ...)`: `pipeline/runner.py:431-444`. Stop check `:663-666` (`if to_stage is not None and stage == to_stage: break`). Checkpoint is written before the break (`:659-661`).
- CLI exposes `--to-stage` (`cli.py:1211-1213`, parsed `:349-365`), `--auto-approve` (`:1214-1216`).
- Gate: stage 5 `LITERATURE_SCREEN` is a gate (`pipeline/stages.py:109-115`). With `project.mode` other than `full-auto` and no `--auto-approve`, `stop_on_gate=True` (`cli.py:210-221`) and the run blocks at stage 5. Use `auto_approve_gates=True` (or `project.mode: full-auto`).
- Programmatic call is possible: we call `execute_pipeline` directly (needs `run_dir`, `run_id`, `RCConfig`, `AdapterBundle`).

## (3) Does stage 8 emit ranked hypotheses, and in which file? PARTLY

- Stage 8 writes `stage-08/hypotheses.md` (`pipeline/stage_impls/_synthesis.py:232`; evidence ref `:265`) and optionally `novelty_report.json` (`:237-256`). Free markdown.
- Default prompt asks for "at least 2 falsifiable hypotheses ... rationale, measurable prediction, failure condition" (`prompts.default.yaml:116-124`). It is not a ranked list of 10 gaps and not an ARC "gap" object.
- Stage 7 writes `stage-07/synthesis.md` (`_synthesis.py:85`), whose prompt asks for "Cluster Overview, Cluster 1..N, Gap 1..N, Prioritized Opportunities" (`prompts.default.yaml:418-428`). The actual research-gap list lives there.
- Ranking only exists if the opt-in tournament (`config.py:228-229`, `_synthesis.py:114-150`) or debate panel (`:152-170`) is on; neither produces a numeric ranked top-10.
- Consequence: top-10 ranked gaps = a fixed output-format override of `hypothesis_gen` (see 4) plus a parser in `navigator/systems/arc_runner.py`, reading `stage-08/hypotheses.md` (and `stage-07/synthesis.md` as context/fallback). This needs no ARC code patch, but the fixed format override is a protected base override that the improver must not edit.

## (4) How are prompts overridden? Yaml file or per-stage appendix, no code patch

- `PromptManager(overrides_path, domain=, extra_prompts=)`: `prompts/manager.py:102-143`. Built once in `pipeline/executor.py:654-657` from `config.prompts.custom_file`.
- YAML schema (`manager.py:155-179`): top-level `stages: {<stage_name>: {system:, user:, ...}}`, `blocks:`, `sub_prompts:`. Unknown stage names are warned and dropped (`:171`) so a typo silently does nothing: our loader must assert the stage keys exist.
- `config.prompts.custom_file` and `extra_prompts` (stage -> file path or inline text, appended to the user prompt): `config.py:674-684`, parsed `:1010-1014`; `_load_extras` `manager.py:181-240`.
- Defaults: `prompts.default.yaml`. Stage keys used by stages 1-8 include `topic_init`, `search_strategy`, `literature_collect`, `literature_screen`, `knowledge_extract`, `synthesis`, `hypothesis_gen`.
- Proposed split for rule 3: `custom_file` = our frozen base (output format, protected); `extra_prompts` = improver-editable guidance per stage 1-8.

## (5) Cross-run lessons: toggle and storage

- Store: `EvolutionStore(run_dir / "evolution")`, file `lessons.jsonl` (`evolution.py:387-396`). Instantiated at `pipeline/runner.py:873` (write after the run) and `pipeline/_helpers.py:842` (read for every stage overlay). Overlay is injected through `_get_evolution_overlay` (`_helpers.py:816-860`) at stages incl. 3, 4, 5, 6, 7 (`_literature.py:121,491,752,929`, `_synthesis.py:50`).
- Because the path is under the run dir, lessons are per-run by default, i.e. natively isolated. There is NO config toggle for the lessons overlay: `_helpers.py:838-851` always reads it. "A has lessons off" = start A with an empty `run_dir/evolution`; "B/C start from the frozen dev-only store" (historical: B was dropped, D92; C is lessons-off since D94) = copy the frozen `lessons.jsonl` into `run_dir/evolution` before the run.
- Time decay trap: `evolution.py:363-376`, `_time_weight` returns 0 for lessons older than `MAX_AGE_DAYS` (comment says 90 days; 30-day half-life). A frozen store with old timestamps is silently ignored. When seeding, rewrite lesson timestamps to now (or record that the store must be re-stamped at seed time). Not changed by us otherwise.
- What lessons contain: `extract_lessons` (`evolution.py:173-244`) derives them from stage failures, slow stages, quality issues and experiment artifacts, not from gap quality. For a stages 1-8 run, B's "learning" will mostly be error/slowness notes. Worth knowing before claiming B is a meaningful baseline (B was dropped, D92).
- Second cross-run channel (global, not per run): MetaClaw `arc-*` skills in `~/.metaclaw/skills`, hardcoded `pipeline/_helpers.py:55`, read at `:92-93` (skill registry) and `:844` (overlay) regardless of `metaclaw_bridge.enabled`. Written only if `metaclaw_bridge.enabled` and `lesson_to_skill.enabled` (`runner.py:1768-1790`; default `enabled=False`, `config.py:632-645`). Isolation: run ARC with `HOME` pointed at a per-run empty dir.
- Third: `ExperimentMemory(store_dir=run_dir/"experiment_memory")` (`runner.py:474-477`), per run. `MemoryConfig` (`config.py:691-701`, `.researchclaw/memory`) is parsed but I found no reader in the pipeline path: unverified beyond a grep for `MemoryStore(`/`config.memory`.
- Also project-level skills dir `.claude/skills` relative to the ARC checkout and `skills.custom_dirs` (`_helpers.py:85-100`): keep empty or pinned.

## (6) Every other network fetcher or cache

Network:
- OpenAlex `https://api.openalex.org/works` (`literature/openalex_client.py:35`), Semantic Scholar search (`literature/semantic_scholar.py:34`) and batch (`:273`), arXiv (`literature/arxiv_client.py`): all behind `search_papers`, covered by the hook in (1). Called directly (bypassing `search_papers`) from `trends/feeds.py:97-130` (not in stages 1-8).
- Web search augmentation in stage 4: `config.web_search.enabled` defaults to True (`config.py:647-650`); `WebSearchAgent` does Tavily, DuckDuckGo (`web/search.py:196`), Google Scholar (`web/scholar.py`), Crawl4AI crawling (`web/crawler.py`) and PDF extraction (`web/pdf_extractor.py`); invoked at `pipeline/stage_impls/_literature.py:506-560`. Highest leak risk (undated live web). Must set `web_search.enabled: false`; verify the key is read from config.
- Stage 8 novelty check calls `search_papers_multi_query` with default sources (S2, openalex, arxiv) via `literature/novelty.py:230-239`. Covered by the hook; non-blocking and wrapped in try/except (`_synthesis.py:236-256`), so a failing proxy will not stop the run.
- Citation verification `literature/verify.py:602-610` (stage 23, phase 2).
- Stage 10 code search `agents/code_searcher/github_client.py` (GitHub), embeddings `memory/embeddings.py` (OpenAI embeddings), `agents/figure_agent/nano_banana.py`, `hitl/notify.py`, `mcp/transport.py`, `voice/*`, `metaclaw_bridge/prm_gate.py`: not on the stages 1-8 path as far as I read, but present in the tree; container egress policy must be allowlist-only anyway.
- LLM: `llm/client.py` via `urllib.request.urlopen` (`:551,573`) plus an Anthropic adapter (`llm/anthropic_adapter.py`).
Caches:
- Literature cache `.researchclaw_cache/literature` (`literature/cache.py:19,32-33`), keyed by (query, source, limit) with no T in the key; used as fallback on API failure (`search.py:206-221`). Isolate per (system, topic, seed) by running with a per-run cwd, or neutralize.
- Local data that injects papers regardless of time: `data/seminal_papers.yaml`, injected in stage 4 (`_literature.py:463-487`, `data/__init__.py:116-142`). Checked max year in the file: 2021 (grep of `year:`), so no post-T leak for T=2025-08 but it adds papers outside PastSearch; log or disable.
- LLM fallback when no papers are found: stage 4 asks the LLM to invent candidate papers (`_literature.py:488-503`). If PastSearch returns nothing for a query set the run will quietly use hallucinated papers; our hook should raise instead.

## (7) Routing ARC's LLM calls through our `LLM`; cost reporting

- ARC's client is OpenAI-compatible chat completions: `llm/client.py` `LLMConfig` (`:73-95`) with `base_url`, `api_key`, `wire_api`, `primary_model`, `fallback_models` (default fallback chain `gpt-4.1`, `gpt-4o-mini`: set `fallback_models: []` or fallback silently changes the model). Built by `LLMClient.from_rc_config` (`:117-175`), which honors `config.llm.base_url` (override of the provider preset, `:127-132`). There is no Groq preset (`llm/__init__.py:13-53`), so use `provider: openai` with `base_url`.
- Two options: (a) `base_url: https://api.groq.com/openai/v1` directly (works, but no caching, no our cost accounting, no our budget cap); (b) point `base_url` to a small local OpenAI-compatible shim served by our process that forwards to our `LLM` class (caching, budget, per-system tracing, noise-repeat cache bypass). Option (b) needs no ARC patch. Recommended.
- Token usage is available per call (`LLMResponse.prompt_tokens/completion_tokens`, `client.py:56-65`, parsed `:646-656,703-717`).
- ARC's own cost tracker does not exist in this pin: `pipeline/runner.py:510-512` imports `researchclaw.cost_tracker`, but the module is absent (no such file), and the `except Exception: pass` swallows it, so ARC's budget check silently never fires; `hitl/cost_guard.py:111` same. Our own cap must therefore live in the shim, not rely on ARC.

## Caveats for later tasks

1. No native ranked top-10: fixed prompt override of `hypothesis_gen` plus our parser (Task on `arc_runner`).
2. `web_search.enabled` defaults True and `seminal_papers` and the LLM-invented-candidates fallback bypass `PastSearch`: disable or log, and add a test that a run's network calls equal only PastSearch plus the LLM shim.
3. B lessons: no toggle, 90-day expiry, content is failure notes; seed per run dir and re-stamp timestamps. A: empty `evolution`, `HOME` isolated.
4. ARC cost tracker is dead code: budgets live in our shim.

Task 23 note: the search patch (navigator/systems/arc_entry.py) skips a query that fails with a 5xx, timeout or connection error (recorded in /work/search_skips.jsonl), never a 403, and raises when fewer than ceil(n/2) queries succeed. ARC discards every paper on one exception, so this keeps one flaky source from turning stage 4 into placeholders; any skip makes the run degraded (D-T23).

Task 24 note: the zero-LLM-call check (ArcNoLLM, LLM_STAGES = 1,2,3,5,6,7,8) does not cover phase 2 stages 9-23 yet.

- Search proxy latency (Task 28): a query can take about 60 s (OpenAlex) + 60 s (arXiv) + up to 144 s (Semantic Scholar retries) before the proxy answers, close to ARC's 300 s fetch timeout. A client timeout is an OSError, so arc_entry records and skips that query (not silent). Raising the fetch timeout needs an image rebuild: follow-up, not done. The S2 circuit breaker (3 exhausted queries, 120 s cooldown) limits how often this happens.
