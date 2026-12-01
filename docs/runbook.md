# Runbook: the real phase-1 run, in order

Run these steps in this order. Every command below exists in this repo. Steps marked **UNVERIFIED LIVE** have only been tested with fakes, so expect to debug them on the first real run. Steps marked **OPEN ITEM** need code that does not exist yet; build that code first, as a planned task. Record every problem in error.md and every choice in decisions.md.

Run all commands from the repo root.

## 0. Ground rules

- There is no fixed commit point. Commit whenever a step below says so. The test experiment records git HEAD, and the report compares the current HEAD with it. After the experiment starts, only commits that touch `runs/` are allowed (D60). A commit that changes anything else after that point shows up as a red flag in the report.
- Never edit `navigator/scoring/frozen.json`, `threshold.json`, `runs/loop/frozen_round.json` or anything under `runs/loop/states/` by hand.
- Every command that spends money takes a hard USD cap. Use small caps first.
- Health check: run `uv run python scripts/health_check.py` (add `--json` for machine output) any time. It is read-only and makes no network or API call. It reports spend, judge/matcher drift against the baseline and `frozen.json`, git drift, config, dev-baseline progress, stale locks, secrets in `runs/`, model or pilot labels in frozen evidence, doc counters and disk. Exit 1 on any FAIL.

## 1. Install and keys

1. Install the dependencies:

   ```
   uv sync
   ```

2. Copy `.env.example` to `.env` and fill in `GROQ_API_KEY` and `ANTHROPIC_API_KEY`. `SEMANTIC_SCHOLAR_API_KEY` is optional (step 3). `OPENALEX_API_KEY` (free, own $1/day budget; keyless OpenAlex returns 429 after the shared $0.10/day, E-L5) is strongly recommended: the host sources and the search-proxy container use it, the ARC container never gets it, and its value is redacted from logs, errors and the proxy log. Keyed and keyless runs share the search cache and give identical results.
3. The navigator CLIs read the keys from the environment. They do not read `.env` themselves; only `scripts/dry_run.py` does. Export the keys in every new shell:

   ```
   set -a; . ./.env; set +a
   ```

4. Check that the suite is green:

   ```
   uv run pytest -q
   ```

## 1a. Local model (optional): Ollama with qwen3:8b

Only if the team switches the agent to a local model (decisions.md D82, D85, D86). The judge stays on Anthropic. Nothing here has been run against a live Ollama from this repo: **UNVERIFIED LIVE** (the tests use a fake Ollama server).

1. Start Ollama with one request at a time and the model kept loaded, then pull the model:

   ```
   OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=24h ollama serve
   ollama pull qwen3:8b
   ```

   The navigator also serialises its own requests (one in flight per process), but parallel requests from another program would still slow every call.
2. Switch the config: in `navigator/config/base.yaml` replace the `agent:` block with the commented `provider: ollama` block below it. `training_cutoff: null` with `training_cutoff_documented: false` is required, because Qwen3 documents no cutoff; the loader then logs a loud warning that the leak quiz guard is the only control (D86 is OPEN: decide it first). Check the `ollama:` section: `base_url`, `num_ctx` (16384), `timeout_s` (900), `think: false` (true is refused).
3. Memory: the machine has 16 GB RAM and qwen3:8b used about 5.7 GB resident in the spike. Docker Desktop's memory limit must leave about 7 GB for the model: set Docker to 6-8 GB (Settings, Resources), and keep other large programs closed.
4. Keep the laptop awake and on power for the whole run: `caffeinate -dimsu` in a separate terminal (macOS), lid open or an external display attached.
5. Spend caps in USD do nothing for a local model (cost is 0.0). Only the wall clock limits a run; there is no wall-clock stop in code yet, so watch it (docs/cost-estimate.md, local model section).
6. Measured in the controller's spike (Apple M4, 16 GB, qwen3:8b, thinking off): valid JSON on 9/9 gap-list prompts in all three modes (plain, `format: "json"`, a JSON schema); generation about 18.5 tokens/s plain and 15.2 tokens/s with a schema; prompt processing about 110-230 tokens/s; a ~4800-token prompt took ~76 s end to end.
7. Errors: "did not answer ... ollama serve" means Ollama is down or a request outran `timeout_s`; "no model ... ollama pull" means the model is not pulled.
8. Context limit (D88). Ollama silently truncates a prompt longer than `num_ctx`, so the navigator refuses instead:
   - PromptTooLong is raised before sending when the estimate (characters / 3, an overestimate for English) plus the reply allowance (max_tokens, or 1,024) exceeds `num_ctx`.
   - PromptTruncated is raised when Ollama's token counts reach 98 percent of `num_ctx`.
   - In ARC, the shim answers 400 `context_length_exceeded` and the stage fails (ArcStageFailed, trace status `context_overflow`). In S, run_S raises PromptTooLong.
   - Neither is retried. Fix by raising `ollama.num_ctx` or shortening the inputs.
9. S's prompt size at num_ctx 16384. These are estimates from our own estimator, assuming 100-character titles and abstracts at least as long as the cap:

   | single_prompt caps | Estimated tokens (plus 1,024 for the reply) | Result |
   |---|---|---|
   | max_papers 60, abstract_chars 1200 (default) | about 26,600 (27,600) | refused |
   | max_papers 33, abstract_chars 1200 | about 14,700 (15,700) | fits |
   | max_papers 48, abstract_chars 800 | about 14,900 (15,900) | fits |
   | max_papers 25, abstract_chars 800 | about 7,800 (8,900) | fits, with room for longer titles |

   Set `single_prompt.max_papers: 25` and `abstract_chars: 800` in base.yaml for a local run. The SAME caps change what S sees relative to A: S reads a subset of A's retrieved papers (the first max_papers by id, abstracts cut). Record the caps in the report (H3 caveat, D88).
10. Raising `num_ctx` costs memory. The KV cache for qwen3:8b (36 layers, 8 KV heads, head dim 128, fp16) is 2 x 36 x 8 x 128 x 2 bytes, about 147 KB per token. That is about 2.4 GB at 16K and about 4.8 GB at 32K, on top of about 5 GB of weights. These are estimates from the architecture, not measured.
    - At 16K, Ollama needs about 7.5 GB, so Docker 6 GB fits on 16 GB with macOS's own share.
    - At 32K, Ollama needs about 10 GB, which leaves room for only about 4 GB of Docker. That equals the ARC container's own 4g limit and is too tight to run safely. Use 32K only with Docker stopped (S only), or after testing Ollama's KV-cache quantization (`OLLAMA_KV_CACHE_TYPE=q8_0`, roughly halves the cache, unverified here).

11. ARC's reply reserve (D89). ARC sends max_tokens on every call (4096 by default, larger for some calls, for example 8192), and the pre-check reserves it. At num_ctx 16384, an ARC prompt is therefore capped at about 12,288 estimated tokens (about 8,192 for an 8192-token call). ARC's own timeout is set from `ollama.timeout_s` (max(timeout_s + 300, 1800) s), so ARC does not give up and re-send a request Ollama is still working on.
12. Size num_ctx and the S caps on the dry run, BEFORE the loop or the experiment. A context overflow later is a PROTOCOL DEVIATION, not a hiccup: a resume fails again on the same input, and raising `ollama.num_ctx` changes the scientific config hash (ProtocolChanged). Dry-run checklist:
    - Run `scripts/dry_run.py` and the loop and devbaseline dry runs.
    - Read the printed "largest prompts per stage" lines (estimated and actual prompt tokens).
    - Every stage's largest estimate plus its reply reserve must sit well under num_ctx. Leave at least 20 percent margin (assistant suggestion).
    - Any PromptTooLong, PromptTruncated or `upstream_error` stage in the dry run must be fixed before going on.
13. Ollama failures inside ARC (down, model missing, busy, empty reply, repeated 5xx) now fail the stage (ArcStageFailed, trace status `upstream_error`), never ARC's fallback text with zero gaps. The CLIs report them as a one-line refusal with exit 2.

## 2. Docker, the ARC image and the container test

1. Start Docker Desktop (or the Docker daemon).
2. Build the image and run the network-isolation test (Task 5). The test builds the image itself, then checks that the container cannot reach arbitrary hosts and that the search proxy works:

   ```
   uv run pytest tests/test_isolation.py::test_container_blocks_arbitrary_host -v
   ```

   **UNVERIFIED LIVE** on this machine: the test skips when Docker is not running.
3. Optional smoke run: one real ARC run on a dry topic under a hard cap.

   ```
   uv run python scripts/dry_run.py --cap 2.0 --system A
   ```

   Add `--build` to rebuild the image first. Write the printed spend into docs/cost-estimate.md by hand. **UNVERIFIED LIVE**.

## 3. Semantic Scholar key (optional)

Put `SEMANTIC_SCHOLAR_API_KEY` in `.env`. Without it, the Semantic Scholar source runs unauthenticated, at the lower free rate.

## 4. The dev baseline (Task 19) and the optional dev-seed lessons store

Since D94 C runs lessons-off like A: the lessons store is NOT required by the noise run, the loop or the experiment, and `build-lessons` is an optional tool (ARC wrote zero lessons in stages 1-8 on 5 dry topics, D83). Skip the lessons steps below unless you want the store for its own sake.

Run these before labeling, in this order. None of them is run by the loop or the experiment. All three use the dev topics only and hold `runs/loop/loop.lock`, so they cannot run beside the loop or the experiment. `build-lessons` and `run-baseline` run in dry mode by default (dry topics, everything under `runs/loop/dry/`). A dry run still calls the LLMs, so it needs `--total-cap` too. Each command prints a cost and token estimate before it starts, and runs the leak guards (they make LLM and search calls) after its free checks and before the first run; a failed guard stops it before any run. A budget stop exits 3 and can be resumed: rerun with a raised cap.

1. Dry run of both, small caps:

   ```
   uv run python -m navigator.devbaseline build-lessons --total-cap 3
   uv run python -m navigator.devbaseline run-baseline --total-cap 5
   ```

2. Build the frozen lessons store. This is one A_harvest run per dev topic (A with the per-launch lessons reset off), `--seeds 1` by default. The store is written once to `navigator/lessons/dev_seed/lessons.jsonl` with `MANIFEST.json` (provenance, counts, sha256) and made read-only. It refuses to overwrite a non-empty store. If ARC extracted no lessons it writes nothing and says so (NoLessonsHarvested); the team then decides what to do (D61) and records it.

   ```
   uv run python -m navigator.devbaseline build-lessons --live --confirm-live --total-cap 10
   git add navigator/lessons/dev_seed && git commit -m "chore: frozen dev_seed lessons store"
   ```

   Read the printed summary. For stages 1-8 ARC's lessons are failure and decision notes, so C's starting store may carry little beyond A (system B was dropped for this reason, D92). **UNVERIFIED LIVE**: nobody knows yet how many lessons this yields.

   - The build refuses (LessonLeak, nothing written) a lesson that names the area of any topic outside the dev topics (areas from `navigator/topics/topics.json`).
   - Lessons that look like infrastructure failures (container, timeout, network) are kept and listed in `MANIFEST.json` under `infra_flagged`. Both team members review that list and record what to do in decisions.md before the dev baseline.
   - The directory is made read-only (a-w). C copies only the file `MANIFEST.json` names, after checking its sha256; any mismatch, a missing manifest or a stray edit stops them with LessonsStoreCorrupt.
   - Crash recovery: the manifest is written first as `MANIFEST.pending.json`, then the store, then the manifest is renamed. If a crash leaves `MANIFEST.pending.json` next to `lessons.jsonl`, every reader refuses the store. Recover with (it finalizes only if the store's sha256 matches the pending record):

     ```
     uv run python -m navigator.devbaseline finalize-manifest
     ```

     If it refuses, delete `MANIFEST.pending.json` and `lessons.jsonl` (chmod u+w the directory first) and run build-lessons again.
   - The store directory becomes read-only. Before any git operation that rewrites files under it (checkout, rebase, pull, stash pop touching `navigator/lessons/dev_seed/`), run `chmod u+w navigator/lessons/dev_seed`, then `chmod a-w navigator/lessons/dev_seed` afterwards.
   - If build-lessons stops with LessonLeak after a paid harvest, a rerun fails the same way (the harvested runs are cached). Procedure:
     1. Both team members read the named lesson's text and the topic it matched.
     2. Record in decisions.md which lessons to exclude and why (by their exact description). This is an exclusion list, decided before the rebuild.
     3. Rebuild the store with that exclusion applied. No code for this exists yet: implement it as a reviewed change that reads the recorded list, then rerun build-lessons. The leak check matches full area strings only, so a paraphrase passes; human review of the store, including infra_flagged, stays the real control.
   - Lesson expiry: ARC drops lessons older than about 90 days. Lessons are re-stamped only when a run's snapshot is created, so a C run resumed long after its start would lose them. A C unit whose snapshot is older than 60 days is refused on resume (SnapshotTooOld): record it in decisions.md and start that unit in a new run dir.
3. Dev baseline: S and A on the 10 dev topics, 3 seeds each (30 ARC runs plus 30 S runs), the future pools, and per-candidate judge scores with the current, not yet frozen, judge prompt. Output goes to `runs/loop/dev_baseline/`. A finished baseline is rerun only with `--new-baseline`, which archives the old directory. An unfinished one is resumed by rerunning the same command; `--new-baseline` refuses it, and only `--archive-unfinished` archives it and starts over. Nothing is deleted.

   ```
   uv run python -m navigator.devbaseline run-baseline --live --confirm-live --total-cap 40
   ```

   **UNVERIFIED LIVE**.
4. Export the labeling inputs (no spend):

   ```
   uv run python -m navigator.devbaseline export-labeling-inputs --out labeling/inputs.json
   ```

   The file records the judge prompt's sha256. If `navigator/scoring/judge_prompt.txt` changes afterwards, make-pairs refuses the file as stale; rerun step 3 with `--new-baseline` and this step.

## 5. Hand labeling and freezing the judge (Task 12)

D98 (2026-12-01): for this run the two annotators may be Claude Opus and Claude Sonnet label files; add `--allow-model-labels` to `validate` and `freeze` (pilot files are still refused). The frozen record then says `label_source: model` and the numbers measure agreement with Claude annotators, not human validity.

Follow docs/labeling-howto.md exactly. In short:

1. Make the pairs from the step 4 export:

   ```
   uv run python -m navigator.labeling.cli make-pairs --inputs labeling/inputs.json --out-dir labeling --n 100 --seed 0
   ```

2. Each labeler labels separately, in their own terminal, without talking about the pairs:

   ```
   uv run python -m navigator.labeling.cli label --labeler shaurya --pairs labeling/pairs_blind.json
   uv run python -m navigator.labeling.cli label --labeler utkarsh --pairs labeling/pairs_blind.json
   ```

3. Get the pair-mode judge scores, under a hard cap:

   ```
   uv run python -m navigator.labeling.cli pair-scores --blind labeling/pairs_blind.json \
     --key labeling/pairs_key.json --out labeling/pair_scores.json --cap 2
   ```

   **UNVERIFIED LIVE**.
4. Validate:

   ```
   uv run python -m navigator.labeling.cli validate --blind labeling/pairs_blind.json --key labeling/pairs_key.json \
     --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl \
     --pair-scores labeling/pair_scores.json
   ```

5. Freeze. Use `--mode pair` if the array-vs-pair check recommends it:

   ```
   uv run python -m navigator.labeling.cli freeze --blind labeling/pairs_blind.json --key labeling/pairs_key.json \
     --labels-a labeling/labels_shaurya.jsonl --labels-b labeling/labels_utkarsh.jsonl \
     --pair-scores labeling/pair_scores.json --mode array
   ```

6. Commit `navigator/scoring/frozen.json`, `navigator/scoring/threshold.json`, the labels, the key and the pair scores straight away.

## 6. Key papers (Task 13)

1. `navigator/topics/key_papers.json` currently has status "proposed". Regenerate it only if needed:

   ```
   uv run python scripts/propose_key_papers.py
   ```

2. Both team members review the list.
3. Set `"status": "reviewed"` by hand and commit. The loop refuses an unreviewed list.

## 7. Noise floor (Task 14)

The loop's gate needs `runs/loop/noise.json`: the noise of ONE full dev evaluation of the unchanged agent (D64). Write it with the driver, dry run first:

```
uv run python -m navigator.noise_cli --dry-run --total-cap 5
uv run python -m navigator.noise_cli --live --confirm-live --total-cap 40 --per-run-cap 2 --per-round-cap 40
```

- Default `--estimator single-seed`: 5 full dev evaluations with one seed each (seeds 2000-2004), noise = sd / sqrt(seeds per evaluation). `--estimator repeats --repeats 5` runs full gate-protocol evaluations instead (n >= 3, costs seeds-per-evaluation times more).
- The cost estimate is printed first. A live run needs `--confirm-live` and all three caps. A budget stop exits 3; rerun with a raised cap (finished evaluations are cached).
- A rerun with the same protocol resumes and spends nothing; a file from another protocol is refused unless `--overwrite`. It refuses to run while the loop holds `runs/loop/loop.lock`.
- A zero noise on any metric (that metric was identical in every repeat) is refused with exit 2 and is written only with `--allow-zero`; the gate refuses it anyway. Measure with more seeds or repeats instead.
- The dry run writes `runs/loop/dry/noise.json` only; the gate never loads it.
- The file records the agent state it measured: the sha256 of `navigator/config/C.yaml`, of the start state (round-0 snapshot if the loop already wrote it, else the real tree) (no lessons manifest since D94). The loop refuses (NoiseProtocolMismatch) noise measured on another agent state: do not edit C.yaml between this step and the loop. Run dirs created before rev 3 (loop, noise, experiment) refuse to resume with ProtocolChanged or NoiseProtocolMismatch (the protocol hashes changed): start new run dirs after rev 3.
- A rerun on a file written with `--allow-zero` exits 3: the gate refuses that file. Measure again with `--overwrite`.
- Commit the noise file now, before the loop starts:

  ```
  git add runs/loop/noise.json
  git commit -m "chore: noise floor of the unchanged agent"
  ```

Without the live file, the loop stops with NoiseProtocolMismatch. **UNVERIFIED LIVE**.

## 8. Loop dry run

```
uv run python -m navigator.loop --dry-run --total-cap 5
```

This is one round on the dry topics, under `runs/loop/dry/`. It never writes states or a frozen round. **UNVERIFIED LIVE**.

Go/no-go for the live loop: the dry round must prove that ARC can replay one stage from a snapshot (the regression suite depends on it). The CLI prints `replay_check: ok|unavailable|not_exercised`, and `runs/loop/dry/rounds.jsonl` records it as a `replay_check` row.
- `ok` (exit 0): go.
- `unavailable` (exit 4): replay failed. The live loop would drop every gated round after round 1, and C would stay at its start state (a silent null H1). Fix stage replay before step 9.
- `not_exercised` (exit 4): the dry round produced no regression case, so replay was never tried. Rerun the dry run (other dry topics or seeds) until it reports `ok`.

The report also prints how many live rounds were dropped because replay was unavailable.

## 9. Live loop

```
uv run python -m navigator.loop --run --confirm-live --total-cap 100 --rounds 5
```

- A human approves or vetoes each change that passes the gate.
- A budget stop never freezes the loop. To resume, rerun with a raised cap (`--total-cap`, `--per-round-cap`, `--per-run-cap`), or freeze the best state so far (this spends nothing):

  ```
  uv run python -m navigator.loop --finish --confirm-live
  ```

- A stale `runs/loop/loop.lock` from a dead process needs `--break-lock`.

**UNVERIFIED LIVE**.

## 10. Commit the loop's records BEFORE the experiment

The report flags these files if they are uncommitted or modified. Commit them now, before the experiment; a commit made after the experiment starts that touches anything outside `runs/` is a red flag (D60).

```
git add runs/loop/noise.json runs/loop/frozen_round.json runs/loop/rounds.jsonl runs/loop/vetoes.jsonl \
  runs/loop/protocol.json runs/loop/states
git commit -m "chore: loop records at the frozen round"
git status
```

`git status` must show a clean tree, at least under navigator/, scripts/, tests/, vendor/ (ARC), docker/, .dockerignore, pyproject.toml and uv.lock. The experiment refuses a dirty tree (DirtyTree). Build the ARC image from this commit before step 11: its id (`docker image inspect`) is part of the experiment protocol, so do not rebuild it until DONE.json exists.

## 11. Test-topic experiment (runs ONCE)

```
uv run python -m navigator.experiment_cli --confirm-live --total-cap 60 --per-round-cap 60 --per-run-cap 1
```

- One invocation counts as one round for the per-round cap. Without `--per-round-cap`, base.yaml's per_round_usd (30) stops every invocation at $30 even with `--total-cap 60`, so pass it explicitly as above.
- It runs the leak guards first and refuses any second run (DONE.json, attempts log).
- Commit NOTHING between the first start and DONE.json, not even a runs/-only commit (for example of the attempts log after a budget stop). git HEAD is part of the experiment protocol, so any new commit makes every later resume fail with ProtocolChanged. Commit the results only in step 12, after DONE.json exists.
- Do not commit or edit code while it runs: just before DONE.json it checks the clean tree, git HEAD and the source-file sha256s against the protocol again, and any change aborts it with ProtocolChanged and no DONE.json.
- If a crash tore the last line of `runs/experiment_attempts.jsonl`, the experiment refuses to read it. Repair it (it prints the torn line and truncates only that line; it refuses if any earlier line is bad):

  ```
  uv run python -m navigator.experiment_cli --repair-attempts-log
  ```
- A budget stop leaves it resumable. Rerun the same command with a raised cap, from the same commit.
- If a C unit stops with SnapshotTooOld (its snapshot is older than 60 days; ARC would drop its lessons), that is a PROTOCOL DEVIATION. Starting the unit again in a new run dir is a re-roll, which the attempts log forbids (UnitFileMissing). Do not work around it. Record the deviation in decisions.md (unit, dates, cause) and show it in the report's limitations; the team decides whether the experiment result stands.
- Never delete files under `runs/loop/test_eval/` to get a new number.

**UNVERIFIED LIVE**.

## 12. Commit the results

```
git add runs/experiment_attempts.jsonl runs/loop/test_eval/protocol.json runs/loop/test_eval/DONE.json \
  runs/loop/test_eval/scores runs/loop/test_eval/pools
git commit -m "chore: test experiment records"
```

These commits touch only `runs/`, so the report treats the moved HEAD as a note, not a red flag. Gap texts (`gaps/`, `nulls/`) and ARC working dirs stay git-ignored on purpose.

## 12a. Real-label track (optional, report-only)

- A human downloads the SYNERGY CSVs and a SciFact set converted to JSONL; the adapters in `navigator/reallabel/` read them.
- The Docker runner that feeds these records through ARC stage 5 is NOT built yet, so the pipeline cannot produce real-label numbers. Until it exists, `loop.real_label_guard` stays `false`.
- Results go in `runs/loop/reallabel.json` (format in the `navigator/report.py` docstring). Absent file: the report prints "real-label track not run".
- SYNERGY is mostly medical and not time-split: it measures screening quality, not leakage-free discovery. SciFact is report-only; SYNERGY is a guard, not the objective.

## 13. The report

```
uv run python -m navigator.report_cli
```

- It reads files only (no network, no LLM) and writes `runs/loop/report.md`.
- Exit 2 means a blocking check failed; the reason is on stderr.
- Read the "Experiment integrity" and "Red flags" lists before sharing the report.

**UNVERIFIED LIVE** against a real experiment.
