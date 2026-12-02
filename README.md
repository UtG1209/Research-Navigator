# Research Navigator

**Does an AI research agent that edits its own prompts actually get better at finding research gaps, or does it just look better?**
Research Navigator is a pilot study. It takes an autonomous research agent ([AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw), "ARC"), lets it improve itself between runs, and then checks honestly whether the research gaps it proposes were later addressed by real papers it could not have seen.

A DSS Research & Analytics project. Team 3: Utkarsh Gupta and Shaurya.

- **No model is trained.** The agent may only edit its own prompts and two bounded settings, one change per round.
- **The future is scored, not guessed.** The agent sees only papers published before 2025-08-01. A gap counts as good if a paper published afterwards (up to 2026-11-01) addresses it.
- **An improvement must beat measured noise, pass a regression suite and be approved by a human** before it is kept.
- **One confirmatory test.** The frozen agent is run once on 10 held-out topics (H1: system C vs system A). Everything else is exploratory.

**Status (2026-12-01):** the pipeline is built and reviewed (about 1,500 tests), phase 1 of ARC runs end to end on a local model, the dev baseline has run and the judge is frozen. The noise floor, the improvement loop and the held-out test have not run yet, so **there is no H1 result**. Numbers so far are in [`docs/results-log.md`](docs/results-log.md); the next steps are in [`docs/handoff.md`](docs/handoff.md).

## The question and the systems

| System | What it is |
|---|---|
| **S** | One prompt over the retrieved papers. The simple baseline. |
| **A** | Stock ARC, stages 1 to 8 (literature search to a ranked list of gaps). |
| **C** | A plus our self-improvement loop (ARC's own lessons are off). |

A fourth system, B (ARC with its own lessons), was dropped: ARC writes no lessons in stages 1 to 8, so B would equal A (decision D92). The only confirmatory comparison is **C vs A on the held-out topics (H1)**. Paper integrity (H2) and everything else (H3) are exploratory.

## How it works

```mermaid
flowchart LR
  T[25 topics: 10 dev, 10 held-out, 5 dry run] --> P[Past search only: papers before 2025-08-01]
  P --> G[Systems S, A, C propose ranked gaps, 3 seeds]
  F[Future pool: papers after the cut, built once, shared] --> M
  G --> M[SPECTER shortlist: 20 closest later papers per gap]
  M --> J[Claude judge: 1 to 10 per gap and paper]
  J --> H[Hit threshold, per-topic means, bootstrap, permutation test]
  H --> R[Report]
  subgraph Loop on dev topics only
    D[Dev runs] --> TR[Trace and stage evals]
    TR --> I[Improver proposes one prompt change]
    I --> GT[Gate: gain above k times measured noise, regression suite]
    GT --> HU[Human approval]
    HU --> L[Direction ledger]
    L --> D
  end
  GT -. frozen round chosen on dev only .-> X[One-shot test on held-out topics]
  X --> H
```

1. **Past search.** Every search the agent makes goes through a date filter. ARC runs in a container with no network except our search proxy.
2. **Gap generation.** S, A and C each produce a ranked top-10 list of gaps per topic.
3. **Future pool.** For each topic, the papers published after the cut are collected once and shared by all systems.
4. **Matching.** SPECTER embeds each gap and the pool and shortlists the 20 closest later papers.
5. **Judging.** A Claude Haiku judge (a different provider from the agent) scores each gap and paper pair from 1 to 10. A gap's score is the best match in its shortlist. The judge is frozen: prompt, mode, model and hit threshold are hashed and never change after the freeze.
6. **Statistics.** The topic is the unit. Seeds are averaged within a topic, then bootstrap confidence intervals, an exact permutation test and a Wilcoxon test.
7. **The loop** (dev topics only): trace the runs, find stage failures, let the improver propose one change to an allowlisted prompt or setting, keep it only if it clears the gate and a human approves, and log the direction of each change.
8. **Freeze and test.** The round with the best dev score is frozen, then run once on the held-out topics.

## Guards

Most of the work in this repo is making the measurement hard to fool. Each guard fails closed: when it cannot prove something is safe, it stops the run.

| Guard | What it stops | Where | Caught in a real run |
|---|---|---|---|
| Date filter on every source | The agent seeing anything published on or after the cut. Papers with a missing or unparseable date are dropped and logged. | `navigator/search/` | by design, tested |
| Agent-side marker | Scoring code (future pool, judge, matcher) being called from agent code: raises `ForbiddenInAgent`. | `navigator/search/sources.py`, `navigator/guards/` | by design, tested |
| Network sandbox | The ARC container reaching anything except the search proxy. The model and API keys live in a host-side shim; the container holds a placeholder. | `navigator/isolation/`, `docker/`, `navigator/llm_shim.py` | by design, tested |
| Candidate provenance check | Stage 4 candidate papers that did not come through the proxy (invented or placeholder papers) | `navigator/systems/arc_runner.py` | E-L2, E-L4 |
| No-LLM check | ARC running with no model attached (`ArcNoLLM`: zero LLM calls in a stage fails the run) | `navigator/systems/arc_runner.py` | E-L3 |
| Search quorum | A run that loses half its queries finishing anyway (`SearchAborted`) | `navigator/systems/arc_runner.py` | E-L4, E-L5 |
| Search guard and quiz guard | A model or index that already knows post-cutoff findings. Known later papers must not be findable, and the model must fail a quiz on them. | `navigator/guards/` | no failure in the dev baseline |
| Context-overflow guard | A prompt too long for the local model being silently truncated | `navigator/llm.py` | by design, tested |
| Local-model failure | An Ollama outage turning into a half-finished stage (`OllamaUnavailable` fails the stage) | `navigator/llm.py` | E-L7 |
| Config rules | Same provider for agent and judge, a model cutoff less than 3 months before the cut, a scoring date less than 12 months after it | `navigator/config/loader.py` | by design, tested |
| Improver allowlist | The improver editing anything except six prompt overrides plus `research.daily_paper_count` [5, 20] and `research.quality_threshold` [2.0, 8.0]. One change per round, 20 KiB maximum. | `navigator/loop/allowlist.py` | by design, tested |
| Improver information barrier | The improver seeing judge scores, rationales, per-gap scores or any held-out topic | `navigator/loop/` | by design, tested |
| Noise-based gate | Keeping a change that is only noise: gain must exceed k times (k at least 2) the measured standard deviation of one full evaluation. Repeats bypass the LLM cache and vary the seed. Non-finite numbers fail closed. | `navigator/loop/gate.py`, `navigator/loop/noise.py` | by design, tested |
| Regression suite and human approval | A kept change breaking a stage that used to work, or one nobody read | `navigator/loop/regress.py` | by design, tested |
| Judge freeze | Changing the judge, its prompt, mode or threshold after labeling. Freeze needs kappa at least 0.6, at least 10 positives and judge-label Spearman at least 0.5. | `navigator/scoring/freeze.py`, `navigator/labeling/` | E-L12 found and fixed before the freeze |
| Pilot and model label guard | Model-annotated or pilot labels being frozen by accident. Model labels need an explicit opt-in flag and are recorded in the frozen file (D98). | `navigator/labeling/cli.py` | by design, tested |
| One-shot test | Running the held-out test twice or hiding a rerun: clean git tree, recorded HEAD and hashes, an attempts log, a completion marker | `navigator/experiment.py` | by design, tested |
| Spend caps | Running up a bill: hard USD caps per run, per round and in total (`BudgetExceeded`) | `navigator/llm.py` | by design, tested |
| Health check | Silent drift: judge and matcher hashes, git state, config, stale locks, keys left in logs | `scripts/health_check.py` | by design, tested |

"By design, tested" means the guard has automated tests but has not yet fired on a real run. The error numbers point to [`error.md`](error.md), which records what each real failure was and how it was fixed.

## How the repo fits together

Each cluster is an area of the repo (a folder or a topic). One dot is a function, class or concept; a line is a link between two of them (an import, a call, a reference in the docs). The map covers our code and the pinned ARC submodule. ARC has about 12,300 nodes, so only its 350 best-linked ones are drawn; every other area shows all of its nodes. The map is rebuilt with `scripts/graph_areas.py` after `/graphify`; the per-area link table is in [`docs/img/repo-areas.md`](docs/img/repo-areas.md).

![Repo map: 17 areas as clusters. Agent side on the left (LLM layer, search and proxy, systems, isolation, AutoResearchClaw), measurement in the middle (scoring, labeling, guards, integrity, real-label track), the loop and the experiment next, and config, tests, tooling and docs on the right.](docs/img/repo-graph.svg)

| Area | What it is | Where |
|---|---|---|
| Config and types | Pydantic config, shared types, the config loader and its refusals | `navigator/config/`, `navigator/types.py` |
| LLM layer | Budgeted client, Ollama and Anthropic transports, host-side shim | `navigator/llm.py`, `navigator/llm_shim.py` |
| Search | Date-filtered cached search over OpenAlex, arXiv and Semantic Scholar | `navigator/search/`, `docker/search_proxy.py` |
| Systems | S (single prompt) and the ARC runner for A and C | `navigator/systems/` |
| Isolation | Per-run container, snapshots, network rules | `navigator/isolation/` |
| Guards | Search and quiz leak guards | `navigator/guards/` |
| Scoring | Future pool, matcher (SPECTER), judge, statistics, freeze | `navigator/scoring/` |
| Labeling | Pair building, labeling session, validation, pilot tools | `navigator/labeling/` |
| Loop | Trace, evals, improver, gate, noise floor, ledger, orchestrator | `navigator/loop/` |
| Dev baseline | The dev topics run through S and A, and the labeling inputs | `navigator/devbaseline/` |
| Experiment and report | The one-shot test and the results report | `navigator/experiment.py`, `navigator/report.py` |
| Real-label track | SYNERGY and SciFact adapters and metrics (report-only) | `navigator/reallabel/` |
| Integrity | Citation and number checks for the written papers (H2) | `navigator/integrity/` |
| Tooling | Health check, false-keep simulation | `scripts/` |
| Documentation | Spec, plans, decisions, errors, results, runbook, handoff | `docs/`, `decisions.md`, `error.md` |
| ARC | The pinned AutoResearchClaw submodule (never edited) | `vendor/AutoResearchClaw/` |

The interactive version is `graphify-out/graph.html` (not committed: run `/graphify` to rebuild it, then open the file in a browser, search by name, click a dot).

## What has been run so far

| Step | State |
|---|---|
| ARC stages 1 to 8 on a local model (qwen3:8b through Ollama) in Docker | Works, about 30 minutes per topic. The real failures found and fixed on the way are in `error.md`. |
| Dev baseline: 10 dev topics, 3 seeds, systems A and S | Done. Scored with an early unfrozen judge: A 5.896, S 6.153 (not significant, t about -1.4 over 10 topics). Superseded by the frozen judge and not a result. |
| Judge validation and freeze | Frozen 2026-12-01 in pair mode, threshold 7, on labels from two Claude annotators (Opus and Sonnet). This shows agreement with Claude annotators, not human validity; a Claude judge may share their errors. |
| Noise floor, improvement loop, held-out test, report | Not run yet. |

## Run it

You need Python 3.12 or newer, [uv](https://docs.astral.sh/uv/), Docker and, for the local agent, [Ollama](https://ollama.com) with `qwen3:8b`.

```bash
git clone --recurse-submodules https://github.com/UtG1209/Research-Navigator.git
cd Research-Navigator
cp .env.example .env            # fill in ANTHROPIC_API_KEY and the search keys you have
uv sync
uv run pytest -q                # about 1,500 tests
uv run python scripts/health_check.py
```

The commands run in order, with caps and dry runs first, are in [`docs/runbook.md`](docs/runbook.md). The ones you will use most:

| Command | What it does |
|---|---|
| `uv run python scripts/health_check.py` | Read-only check of spend, drift, locks, secrets and disk |
| `uv run python -m navigator.devbaseline run-baseline --live --confirm-live --total-cap 40` | The dev baseline (dry run is the default without `--live`) |
| `uv run python -m navigator.noise_cli --live --confirm-live --total-cap 40` | Measure the noise floor |
| `uv run python -m navigator.loop --run --confirm-live --total-cap 100 --rounds 5` | The improvement loop |
| `uv run python -m navigator.experiment_cli --confirm-live --total-cap 60` | The one-shot held-out test (runs once) |
| `uv run python -m navigator.report_cli` | Write the results report |

Local model settings for a run: `OLLAMA_NUM_PARALLEL=1 OLLAMA_KEEP_ALIVE=20s OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`. Keys live only in the git-ignored `.env`; the ARC container never gets one.

## Working rules

- Every non-trivial decision goes in [`decisions.md`](decisions.md) and every costly error in [`error.md`](error.md).
- Plans are executed task by task, each built by one agent and reviewed by a fresh one.
- Hard rules that protect the science are in [`CLAUDE.md`](CLAUDE.md): the agent never sees the future, the judge and held-out scores are unreachable from agent or improver code, the judge is frozen, and H1 is the only confirmatory test.
- Start a new working session from [`docs/handoff.md`](docs/handoff.md).

## Credits

[AutoResearchClaw](https://github.com/aiming-lab/AutoResearchClaw) (MIT) is the base agent, pinned at one commit. paper-orchestra (Apache-2) inspired the matcher and judge patterns, and a public self-improving-agents talk the loop pattern; no code was copied from either. Search data comes from OpenAlex, arXiv and Semantic Scholar; the matcher uses the SPECTER embedding model.
