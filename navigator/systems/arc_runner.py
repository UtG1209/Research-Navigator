"""Phase 1: run ARC stages 1-8 for one (system, topic, seed) in the locked-down container (docs/arc-hooks.md).

Layout of run_dir (one call = one run):
  checkpoint.json      completed stages and spend; a rerun skips completed stages (never re-spends them)
  result.json          the final Phase1Result; a rerun of a finished run returns it without launching anything
  trace.jsonl          one StageTrace per stage (navigator/loop/trace.py)
  proxy/proxy.jsonl    the search proxy's log of papers returned to ARC: the only source of `retrieved`
  evolution_seed/      pristine lessons copied back into the snapshot before every stage launch
  <snapshot>/          ARC's working dir, mounted as /work (snapshot_for); ARC can write only here
Each stage is its own container launch (--from-stage X --to-stage X), so ARC never runs stage 9+ in phase 1.
Phase 2 (run_full, stages 1-23) uses the same loop and layout; its checkpoint adds "phase": "full" and, after a
recorded stage failure, "failed": {stage: stderr tail}; result.json holds a FullRunResult.

Budget and rate limits: ARC only sees HTTP errors from the shim and would keep retrying, so a watchdog thread
polls the shim. On a budget stop (shim.budget_hit) it kills the container and run_phase1 raises BudgetExceeded
with the checkpoint saved. On a long rate-limit wait (shim answered 503 + Retry-After) it kills the container,
sleeps the Retry-After and relaunches the stage from the checkpoint; the killed attempt's spend is not refunded.
"""
import contextlib
import functools
import hashlib
import itertools
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Callable

import yaml

from navigator.config.loader import Config, load_config
from navigator.isolation import snapshot as _snapshot
from navigator.isolation.container import LABEL, ExitInfo, _docker, kill_arc, run_in_container
from navigator.isolation.snapshot import build_arc_config, snapshot_for
from navigator.llm import BudgetExceeded
from navigator.llm_shim import LLMShim
from navigator.loop.evals import EvalInputMissing, missed_key_papers
from navigator.loop.regress import INPUT_STAGE, CaseOutcome, RegressionCase
from navigator.loop.trace import Tracer, load_trace
from navigator.schemas import parse_gap_list
from navigator.topics.loader import topic_area
from navigator.systems.factory import ROOT, Agent, get_agent, reject_dropped
from navigator.types import FullRunResult, Gap, Paper, Phase1Result

STAGE_NAMES = {1: "TOPIC_INIT", 2: "PROBLEM_DECOMPOSE", 3: "SEARCH_STRATEGY", 4: "LITERATURE_COLLECT",
               5: "LITERATURE_SCREEN", 6: "KNOWLEDGE_EXTRACT", 7: "SYNTHESIS", 8: "HYPOTHESIS_GEN"}
# Phase 2: ARC's Stage IntEnum, vendor researchclaw/pipeline/stages.py:25-62 (9 and 20 are gates: --auto-approve)
FULL_STAGE_NAMES = {**STAGE_NAMES, 9: "EXPERIMENT_DESIGN", 10: "CODE_GENERATION", 11: "RESOURCE_PLANNING",
                    12: "EXPERIMENT_RUN", 13: "ITERATIVE_REFINE", 14: "RESULT_ANALYSIS", 15: "RESEARCH_DECISION",
                    16: "PAPER_OUTLINE", 17: "PAPER_DRAFT", 18: "PEER_REVIEW", 19: "PAPER_REVISION",
                    20: "QUALITY_GATE", 21: "KNOWLEDGE_ARCHIVE", 22: "EXPORT_PUBLISH", 23: "CITATION_VERIFY"}
# ARC prompt keys for stages 1-8 that ARC actually renders; unknown keys are silently dropped by ARC, so we refuse
# them (docs/arc-hooks.md 4). Excluded although ARC knows them: hypothesis_gen (stage 8 never calls
# for_stage("hypothesis_gen"); it uses the hypothesis_synthesize sub-prompt) and literature_collect (only its
# LLM-invented-papers fallback renders it, and that path fails LeakRisk).
OVERRIDE_KEYS = frozenset({"topic_init", "problem_decompose", "search_strategy", "literature_screen",
                           "knowledge_extract", "synthesis"})
OVERRIDES_DIR = ROOT / "navigator/loop/overrides"
BASE_PROMPTS = Path(__file__).resolve().parent / "prompts" / "base.yaml"
MAX_GAPS = 10
# ARC's canned stage-8 text when every perspective (or the debate) fails: vendor
# researchclaw/pipeline/_helpers.py:1591-1604 (_default_hypotheses), used at stage_impls/_synthesis.py:176,188,195.
ARC_DEFAULT_HYPOTHESES = re.compile(r"\A# Hypotheses\s+## H1\s+Increasing protocol control for ")
REPAIR_SYSTEM = (  # frozen: one reformatting retry when stage 8 output does not parse (never invents gaps)
    "Reformat the research gaps stated in the text below into a JSON array, most important first: "
    '[{"rank": 1, "text": "..."}, ...]. At most 10 items. Use only gaps the text states; do not add, merge or '
    "invent any. If the text states no gaps, return []. Return only the JSON array.")

# A with lessons ON and the D30 per-launch lessons reset DISABLED, so ARC's own end-of-launch lessons accumulate
# over the run's 8 launches and are harvested afterwards. ONLY build_dev_seed uses it (harvest_lessons_into), only
# on dev topics; A in the baseline and the experiment stays stock with lessons off (decisions.md D61).
HARVEST_VARIANT = "A_harvest"

_RUN_LOCK = threading.Lock()  # one ARC run at a time per process (see factory.py)


LLM_STAGES = frozenset({1, 2, 3, 5, 6, 7, 8})  # ARC stages that call the model (4 is search only)


class LeakRisk(RuntimeError):
    """A paper reached ARC without passing through the search proxy (rule 1). The run fails closed."""


class ArcNoLLM(RuntimeError):
    """An ARC stage that needs the model finished without one call reaching the shim: ARC ran its offline
    fallback (canned placeholder output). Never a result (E-L3)."""


class ArcStageFailed(RuntimeError):
    pass


class RateLimited(ArcStageFailed):
    """Still rate limited after max_pauses: transient, so run_full leaves the run resumable instead of recording it."""


class ShimPortInUse(RuntimeError):
    """The shim port is bound: another runner (or an orphan) is alive. Refuse rather than share its LLM traffic."""


class EmptyLessonsStore(RuntimeError):
    """C asked to run while navigator/lessons/dev_seed/ holds no lessons, so C would start from nothing."""


class ConfigModelMismatch(ValueError):
    """The merged ARC config asks for a model the shim does not allow (every call would get a 403)."""


class GapParseError(ValueError):
    pass


class SnapshotTooOld(RuntimeError):
    """A C run would resume from a snapshot older than MAX_SNAPSHOT_AGE_DAYS: ARC drops lessons older than about
    90 days (their timestamps are re-stamped only when the snapshot is created), so C would silently lose them."""


MAX_SNAPSHOT_AGE_DAYS = 60  # well inside ARC's ~90-day lesson expiry (Task 21 B4)


def _utcnow():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)


def _check_snapshot_age(system: str, run_dir: Path, ck: dict) -> None:
    if system != "C":
        return
    from datetime import datetime, timezone
    created = ck.get("snapshot_created")
    t = datetime.fromisoformat(created) if created else datetime.fromtimestamp(
        (run_dir / "evolution_seed").stat().st_mtime, timezone.utc)  # checkpoints from before Task 21
    age = (_utcnow() - t).days
    if age > MAX_SNAPSHOT_AGE_DAYS:
        raise SnapshotTooOld(f"{run_dir}: its snapshot was created {age} days ago (> {MAX_SNAPSHOT_AGE_DAYS}); ARC "
                             "drops lessons older than about 90 days, so resuming would run without the dev lessons. "
                             "Do not resume it: record this in decisions.md. Outside the test experiment, start the unit in a new "
                             "run dir; inside it that is a forbidden re-roll: record a protocol deviation (runbook "
                             "section 11).")


def docker_launch(cmd, workdir, *, tag, proxy_log_dir, shim_port, timeout_s, run_label,
                  search_sources=None) -> ExitInfo:
    return run_in_container(cmd, workdir, {}, timeout_s, tag=tag, proxy_log_dir=proxy_log_dir, shim_port=shim_port,
                            label=run_label, search_sources=search_sources)


def _ids(docker, flt: str) -> list[str]:
    return (docker("ps", "-aq", "--filter", flt).stdout or "").split()


def sweep_stale(docker=_docker) -> None:
    """Remove every container and network an earlier (killed) runner left behind. Call only while holding the
    shim port, so no live runner can own them."""
    if ids := _ids(docker, f"label={LABEL}"):
        docker("rm", "-f", *ids)
    if nets := (docker("network", "ls", "-q", "--filter", f"label={LABEL}").stdout or "").split():
        docker("network", "rm", *nets)


def cleanup_run(run_label: str, docker=_docker) -> None:
    """Kill this run's containers (run_in_container normally removes them; this covers an aborted launch)."""
    if ids := _ids(docker, f"label={LABEL}={run_label}"):
        docker("rm", "-f", *ids)


# ---------------- gaps ----------------

def _extract_json(text: str):
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    for cand in (text.strip(), fence.group(1) if fence else None,
                 text[text.find("["):text.rfind("]") + 1] if "[" in text else None):
        if cand:
            try:
                return json.loads(cand)
            except ValueError:
                pass
    raise GapParseError("no JSON found")


def parse_checked(text: str, provider: str | None) -> tuple[list[Gap], int]:
    """parse_gaps, plus the pydantic GapList check when the provider decodes against that schema (ollama, D87).
    parse_gaps' result is returned; a schema failure raises GapParseError into the caller's retry-once path."""
    gaps = parse_gaps(text)
    if provider == "ollama":
        parse_gap_list(text)
    return gaps


def provider_of(llm) -> str | None:
    return getattr(getattr(llm, "spec", None), "provider", None)  # test fakes may carry no spec


def parse_gaps(text: str) -> tuple[list[Gap], int]:
    """Ranked gaps from the stage 8 JSON: sorted by the model's rank, empty and duplicate texts (case and
    whitespace normalised) dropped and counted, cut to 10, re-ranked 1..n. Never pads."""
    data = _extract_json(text)
    if isinstance(data, dict):
        data = data.get("gaps")
    if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
        raise GapParseError("expected a list of {rank, text} objects")
    order = sorted(range(len(data)), key=lambda i: (data[i].get("rank") if isinstance(data[i].get("rank"), int)
                                                    else 10**9, i))
    texts, seen, dropped = [], set(), 0
    for i in order:
        t = data[i].get("text")
        t = t.strip() if isinstance(t, str) else ""
        key = " ".join(t.lower().split())
        if not key or key in seen:
            dropped += 1
            continue
        seen.add(key)
        texts.append(t)
    return [Gap(text=t, rank=r) for r, t in enumerate(texts[:MAX_GAPS], 1)], dropped


# ---------------- proxy log and leak guard ----------------

def _log_entries(log: Path) -> list[dict]:
    if not log.exists():
        return []
    return [json.loads(ln) for ln in log.read_text().splitlines() if ln.strip()]


def skipped_queries(snap: Path) -> list[str]:
    """Queries ARC's search patch skipped (container-written snap/search_skips.jsonl), unique, first-seen order."""
    f = snap / "search_skips.jsonl"
    rows = [json.loads(ln) for ln in f.read_text().splitlines() if ln.strip()] if f.exists() else []
    return list(dict.fromkeys(r["q"] for r in rows))


def retrieved_from_log(log: Path) -> list[Paper]:
    out: dict[str, Paper] = {}
    for e in _log_entries(log):  # an error row (a failed query) has no "papers"
        for p in e.get("papers", []):
            out.setdefault(p["id"], Paper.model_validate(p))
    return list(out.values())


class SearchAborted(RuntimeError):
    """Stage 4 lost its search quorum (E-L4): ARC then writes LLM-invented candidates, so the stage is discarded.
    Transient infrastructure stop (rate limit), NOT a leak: nothing leaked, the run is resumable from the cache."""


def check_search_quorum(snap: Path) -> None:
    f = snap / "search_aborted.json"
    if f.exists():
        try:
            d = json.loads(f.read_text())
            what = f"{d['failed']} of {d['queries']} queries failed"
        except (ValueError, KeyError, TypeError):  # killed mid-write or hand-edited: still an abort
            what = "too many queries failed (marker unreadable)"
        raise SearchAborted(f"stage 4 search aborted: {what} (rate limit?); ARC's fallback candidates are discarded")


def check_no_leak(snap: Path, log: Path, required: bool = False) -> None:
    """Every stage-04 candidate must be a paper the proxy returned (same id and title). Catches ARC's seminal
    injection, its LLM-invented candidates and its placeholder papers, whatever route they take.
    required: stage 4 has run, so a missing candidates file cannot be verified and fails closed."""
    f = snap / "stage-04" / "candidates.jsonl"
    if not f.exists():
        if required:
            raise LeakRisk("stage-04/candidates.jsonl missing after stage 4: cannot verify where papers came from")
        return
    seen = {p["id"]: p["title"] for e in _log_entries(log) for p in e.get("papers", [])}
    for ln in f.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        pid = row.get("paper_id") or row.get("id")
        if pid not in seen or seen[pid] != row.get("title"):
            raise LeakRisk(f"stage-04 candidate {pid!r} did not come through the search proxy")


# ---------------- config and checkpoint ----------------

def prepare_arc_config(system: str, snap: Path, overrides_dir: Path | None = None,
                       config_path: Path | None = None, cfg: Config | None = None) -> dict:
    """Merged ARC config plus prompts: the frozen base override for all; extra_prompts from overrides_dir (default
    OVERRIDES_DIR) for C only. config_path replaces the condition YAML (the loop passes a copy's C.yaml as data)."""
    cfg = build_arc_config(system, snap, config_path, cfg)  # the run Config in, the merged ARC config out
    overrides_dir = Path(overrides_dir) if overrides_dir is not None else OVERRIDES_DIR
    cfg.pop("navigator", None)
    (snap / "prompts").mkdir(exist_ok=True)
    shutil.copy(BASE_PROMPTS, snap / "prompts" / "base.yaml")
    extra = {}
    if system == "C":
        files = sorted(p for p in overrides_dir.glob("*.md") if p.name != "README.md")
        if bad := [p.stem for p in files if p.stem not in OVERRIDE_KEYS]:
            raise ValueError(f"unknown ARC stage keys in {overrides_dir}: {bad}")
        if files:
            (snap / "prompts" / "extra").mkdir()
        for p in files:
            shutil.copy(p, snap / "prompts" / "extra" / p.name)
            extra[p.stem] = f"/work/prompts/extra/{p.name}"
    cfg["prompts"] = {**(cfg.get("prompts") or {}), "custom_file": "/work/prompts/base.yaml", "extra_prompts": extra}
    (snap / "arc_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return cfg


def _save(run_dir: Path, ck: dict) -> None:
    tmp = run_dir / "checkpoint.json.tmp"
    tmp.write_text(json.dumps(ck))
    os.replace(tmp, run_dir / "checkpoint.json")  # atomic: a crash never leaves a half checkpoint


def _open_checkpoint(system: str, topic: str, seed: int, run_dir: Path, overrides_dir: Path | None = None,
                     config_path: Path | None = None, phase: str = "1", cfg: Config | None = None) -> dict:
    """system may be HARVEST_VARIANT: recorded as such (never resumed as plain A), prepared exactly as A.
    phase "full" (run_full) is recorded in the checkpoint; phase 1 checkpoints carry no phase key (format unchanged)."""
    arc_system = "A" if system == HARVEST_VARIANT else system
    p = run_dir / "checkpoint.json"
    ident = {"system": system, "topic": topic, "seed": seed, **({"phase": phase} if phase != "1" else {})}
    if p.exists():
        ck = json.loads(p.read_text())
        got = {**{k: ck[k] for k in ("system", "topic", "seed")}, **({"phase": ck["phase"]} if "phase" in ck else {})}
        if got != ident:
            raise ValueError(f"checkpoint in {run_dir} belongs to {list(got.values())}, not {list(ident.values())}")
        return ck
    snap = snapshot_for(arc_system, topic, seed, run_dir)  # raises SnapshotExists rather than reuse unknown state
    prepare_arc_config(arc_system, snap, overrides_dir, config_path, cfg)
    shutil.copytree(snap / "evolution", run_dir / "evolution_seed")
    ck = {**ident, "snapshot": snap.name, "completed": [], "spent_usd": 0.0, "snapshot_created": _utcnow().isoformat()}
    _save(run_dir, ck)
    return ck


def _reset_lessons(snap: Path, run_dir: Path) -> None:
    # ARC appends lessons at the end of every launch; one launch per stage would otherwise feed a run's own
    # lessons into its later stages (A must stay lessons-off, C must see only the frozen dev store).
    shutil.rmtree(snap / "evolution")
    shutil.copytree(run_dir / "evolution_seed", snap / "evolution")


def arc_cmd(topic: str, stage: int) -> list[str]:
    name = FULL_STAGE_NAMES[stage]
    return ["python", "-m", "navigator.systems.arc_entry", "run", "--config", "/work/arc_config.yaml",
            "--output", "/work", "--topic", topic, "--from-stage", name, "--to-stage", name,
            "--auto-approve", "--skip-preflight"]


# ---------------- run ----------------

def _check_config_path(config_path: Path | None, states_dir: Path | None = None) -> None:
    """config_path must be the real C.yaml, <states_dir>/round-<n>/C.yaml of the CALLER's loop (states_dir given,
    compared after resolving, never by name alone) or the C.yaml of a registered improver copy; anything else raises
    ValueError (it is merged into ARC's config)."""
    if config_path is None:
        return
    from navigator.loop.allowlist import _COPIES, C_CONFIG
    p = Path(os.path.realpath(config_path))
    sd = Path(os.path.realpath(states_dir)) if states_dir is not None else None
    in_states = (sd is not None and p.is_relative_to(sd) and p.name == "C.yaml" and p.parent.parent == sd
                 and re.fullmatch(r"round-\d+", p.parent.name) is not None)
    ok = p == Path(os.path.realpath(ROOT / C_CONFIG)) or in_states or any(p == c / C_CONFIG for c in _COPIES)
    if not ok:
        raise ValueError(f"config_path {config_path} is not the real C.yaml, a loop state or an improver copy")


def _check_lessons(system: str, allow_empty: bool) -> None:
    """C: the store must match its MANIFEST.json (LessonsStoreCorrupt, always) and be non-empty (unless allowed)."""
    if system in ("A", HARVEST_VARIANT):
        return
    if not _snapshot.store_files() and not allow_empty:
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} has no lessons file; {system} would equal A "
                                "(pass allow_empty_lessons=True only for a dry run)")


def run_phase1(system: str, topic: str, seed: int, run_dir: Path, *, cfg: Config | None = None,
               agent: Agent | None = None, launch=docker_launch, kill=kill_arc, sleep=time.sleep,
               poll_s: float = 1.0, stage_timeout_s: int = 3600, max_pauses: int = 20, docker=_docker,
               allow_empty_lessons: bool = False, overrides_dir: Path | None = None,
               config_path: Path | None = None, states_dir: Path | None = None,
               harvest_lessons_into: Path | None = None, search_sources: tuple[str, ...] | None = None) -> Phase1Result:
    """seed only names the run (snapshot dir); it is not passed to ARC or the LLM, so replicates differ by
    sampling noise alone, the same for every system. overrides_dir / config_path (default OVERRIDES_DIR and
    navigator/config/<system>.yaml) are read as data when the run is first prepared; a resumed run keeps the
    config its checkpoint was made with.
    harvest_lessons_into (build_dev_seed only, D61): run A as HARVEST_VARIANT (lessons reset disabled) and copy the
    run's evolution/lessons.jsonl into that dir after the run, whatever its outcome. Refused for any other system.
    search_sources (scripts/dry_run.py only, D-T26): narrows the proxy's sources; the result then carries
    search_sources and nondefault_sources=True. None (every other caller) = the default pair, unmarked."""
    reject_dropped(system)
    if harvest_lessons_into is not None and search_sources is not None:
        raise ValueError("search_sources cannot be combined with harvest_lessons_into")
    if harvest_lessons_into is None and system != HARVEST_VARIANT:
        from navigator.search.sources import DEFAULT_SOURCES
        sources = _recorded_sources(Path(run_dir), search_sources)
        res = _run_phase1(system, topic, seed, run_dir, cfg, agent, launch if sources == DEFAULT_SOURCES else functools.partial(launch, search_sources=sources),
                          kill, sleep, poll_s, stage_timeout_s, max_pauses, docker, allow_empty_lessons,
                          overrides_dir, config_path, states_dir)
        return res.model_copy(update={"search_sources": list(sources), "nondefault_sources": sources != DEFAULT_SOURCES})
    if system == HARVEST_VARIANT:
        raise ValueError(f"{HARVEST_VARIANT} runs only through run_phase1('A', ..., harvest_lessons_into=...)")
    if harvest_lessons_into is not None:
        if system != "A":
            raise ValueError(f"harvest_lessons_into is for system A only (the {HARVEST_VARIANT} variant), not {system}")
        try:
            return _run_phase1(HARVEST_VARIANT, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s,
                               stage_timeout_s, max_pauses, docker, allow_empty_lessons, overrides_dir, config_path,
                               states_dir)
        finally:
            _harvest(Path(run_dir), Path(harvest_lessons_into))
    return _run_phase1(system, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s, stage_timeout_s,
                       max_pauses, docker, allow_empty_lessons, overrides_dir, config_path, states_dir)


SOURCES_FILE = "sources.json"


class SourcesMismatch(ValueError):
    """A resume asked for other proxy search sources than the run started with (D-T26)."""


def _recorded_sources(run_dir: Path, requested: tuple[str, ...] | None) -> tuple[str, ...]:
    """The sources this run uses, recorded in run_dir/sources.json at first launch (default pair included) and
    binding on every resume. requested None = keep the record (default pair for a new run). Fail closed: a
    differing request, a malformed record, or a run dir with a checkpoint but no record (made before D-T26) is
    refused with SourcesMismatch."""
    from navigator.search.sources import DEFAULT_SOURCES, parse_sources
    f = run_dir / SOURCES_FILE
    req = None if requested is None else parse_sources(",".join(requested))
    if f.exists():
        try:
            rec = parse_sources(",".join(json.loads(f.read_text())["search_sources"]))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise SourcesMismatch(f"{f} is malformed ({type(e).__name__}); not resuming") from None
        if req is not None and req != rec:
            raise SourcesMismatch(f"run {run_dir.name} started with search sources {list(rec)}, not {list(req)}")
        return rec
    if (run_dir / "checkpoint.json").exists():
        raise SourcesMismatch(f"run {run_dir.name} has a checkpoint but no {SOURCES_FILE} (made before D-T26): "
                              "its sources are unknown; start a new run dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    req = req or DEFAULT_SOURCES
    tmp = run_dir / (SOURCES_FILE + ".tmp")
    tmp.write_text(json.dumps({"search_sources": list(req)}))
    os.replace(tmp, f)
    return req


def _harvest(run_dir: Path, dest: Path) -> None:
    """Copy the run's ARC lessons store into dest (atomic). No checkpoint (nothing launched): nothing to copy."""
    ck = run_dir / "checkpoint.json"
    if not ck.exists():
        return
    src = run_dir / json.loads(ck.read_text())["snapshot"] / "evolution" / "lessons.jsonl"
    dest.mkdir(parents=True, exist_ok=True)
    tmp = dest / "lessons.jsonl.tmp"
    tmp.write_bytes(src.read_bytes() if src.exists() else b"")
    os.replace(tmp, dest / "lessons.jsonl")


def _run_phase1(system, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s, stage_timeout_s, max_pauses,
                docker, allow_empty_lessons, overrides_dir, config_path, states_dir) -> Phase1Result:
    return _run_arc(system, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s, stage_timeout_s,
                    max_pauses, docker, allow_empty_lessons, overrides_dir, config_path, states_dir,
                    STAGE_NAMES, "1", Phase1Result, lambda snap, log, agent, tracer, ck: _finish(snap, log, agent,
                                                                                               tracer, topic))


def _run_arc(system, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s, stage_timeout_s, max_pauses,
             docker, allow_empty_lessons, overrides_dir, config_path, states_dir, stages, phase, model, finish):
    """The shared stage loop of run_phase1 (phase "1") and run_full (phase "full"). In phase full a stage that
    fails (ArcStageFailed other than RateLimited) is recorded in ck["failed"] and ends the run: the result is
    written and a rerun returns it (never relaunched). Phase 1 raises it, as before."""
    _check_config_path(config_path, states_dir)
    cfg = cfg or load_config(ROOT / "navigator/config/base.yaml")
    agent = agent or get_agent(cfg)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    done = run_dir / "result.json"
    if done.exists():
        _open_checkpoint(system, topic, seed, run_dir, phase=phase)  # identity check before returning a result
        return model.model_validate_json(done.read_text())
    _check_lessons(system, allow_empty_lessons)
    if (run_dir / "checkpoint.json").exists():  # a resume: refuse a C snapshot whose lessons may have expired
        _check_snapshot_age(system, run_dir, json.loads((run_dir / "checkpoint.json").read_text()))
    with _shim_session(cfg, agent, docker) as (shim, run_label):
        ck = _open_checkpoint(system, topic, seed, run_dir, overrides_dir, config_path, phase, cfg)
        snap, log = run_dir / ck["snapshot"], run_dir / "proxy" / "proxy.jsonl"
        log.parent.mkdir(exist_ok=True)
        tracer = Tracer(run_dir)  # trims a fragment left by a crash mid-write (6a fix)
        agent.tracker.new_run()
        agent.tracker.run = ck["spent_usd"]  # per-run cap counts spend from before a resume

        def save_spend():
            ck["spent_usd"] = agent.tracker.run
            _save(run_dir, ck)
        for stage in stages:
            if ck.get("failed"):  # a recorded stage failure ends the run, also on a resume (never relaunched)
                break
            if stage in ck["completed"]:
                continue
            agent.tracker.check(f"arc stage {stage}")
            try:
                try:
                    _run_stage(stage, topic, snap, run_dir, log, agent, tracer, shim, launch, kill, sleep, poll_s,
                               stage_timeout_s, max_pauses, run_label, save_spend,
                               reset_lessons=system != HARVEST_VARIANT)
                except ArcStageFailed as e:
                    if phase == "1" or isinstance(e, RateLimited):
                        raise
                    ck["failed"] = {str(stage): str(e)[-2000:]}
                    break
                check_search_quorum(snap)
                check_no_leak(snap, log, required=stage >= 4)
                ck["completed"].append(stage)
            finally:
                save_spend()  # every outcome: success, failure, LeakRisk, budget stop, interrupt
        try:
            result = finish(snap, log, agent, tracer, ck)
        finally:
            save_spend()
    tmp = run_dir / "result.json.tmp"
    tmp.write_text(result.model_dump_json())
    os.replace(tmp, done)
    return result


@contextlib.contextmanager
def _shim_session(cfg: Config, agent: Agent, docker):
    """One ARC session: process lock, shim bound and started, stale containers swept; always cleaned up."""
    with _RUN_LOCK:
        try:  # binding the port first: if another runner is alive we must not touch its containers
            shim = LLMShim(agent.llm, {cfg.agent.model}, cfg.shim.host, cfg.shim.port, max_wait_s=cfg.shim.max_wait_s)
        except OSError as e:
            raise ShimPortInUse(f"shim port {cfg.shim.host}:{cfg.shim.port} is in use: {e}") from e
        shim.start()  # started before any raise: LLMShim.stop() blocks forever on a server that never served
        run_label = f"nav-{uuid.uuid4().hex[:12]}"
        try:
            sweep_stale(docker)
            yield shim, run_label
        finally:
            shim.stop()
            cleanup_run(run_label, docker)


def _tree_sha(d: Path) -> str | None:
    if not d.exists():
        return None
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        h.update(p.relative_to(d).as_posix().encode() + b"\0" + (p.read_bytes() if p.is_file() else b"dir") + b"\0")
    return h.hexdigest()


def replay_stage(case: RegressionCase, overrides_dir: Path, config_path: Path, run_dir: Path, *, suite_dir: Path,
                 check_gaps: Callable[[RegressionCase, list[Gap]], CaseOutcome] | None = None,
                 key_papers: list[dict] | None = None, cfg: Config | None = None, agent: Agent | None = None,
                 launch=docker_launch, kill=kill_arc, sleep=time.sleep, poll_s: float = 1.0,
                 stage_timeout_s: int = 3600, max_pauses: int = 20, docker=_docker,
                 states_dir: Path | None = None) -> CaseOutcome:
    """Re-run ONE stage (case.stage) of system C from the case's snapshotted stage input, with the given overrides
    and C.yaml (data only), and evaluate the case's check. key_paper_kept: the target (matched on every id of its
    key_papers entry when given) must be in the replayed stage-5 shortlist. Stage-8 checks: check_gaps (scoring
    side, supplied by the loop) gets the replayed gaps. run_dir/outcome.json stores the outcome; a rerun returns it
    without launching. A replay that creates or changes stage-04 candidates raises LeakRisk (the stage-04 input
    passed the proxy check in its original run; nothing else may add candidates)."""
    if case.stage == 8 and check_gaps is None:
        raise ValueError("stage-8 replays need check_gaps (the scoring-side check)")
    _check_config_path(config_path, states_dir)
    cfg = cfg or load_config(ROOT / "navigator/config/base.yaml")
    agent = agent or get_agent(cfg)
    run_dir, done = Path(run_dir), Path(run_dir) / "outcome.json"
    if done.exists():
        return CaseOutcome.model_validate_json(done.read_text())
    src = Path(suite_dir) / case.stage_input_path / f"stage-{INPUT_STAGE[case.stage]:02d}"
    if not src.is_dir():
        raise EvalInputMissing(f"{src} missing: the case's stage input was not snapshotted")
    if run_dir.exists():
        shutil.rmtree(run_dir)  # an unfinished replay: its partial snapshot is not reusable
    run_dir.mkdir(parents=True)
    area = topic_area(case.topic_id)
    with _shim_session(cfg, agent, docker) as (shim, run_label):
        snap = snapshot_for("C", area, 0, run_dir)
        prepare_arc_config("C", snap, overrides_dir, config_path, cfg)
        shutil.copytree(snap / "evolution", run_dir / "evolution_seed")
        shutil.copytree(src, snap / src.name)
        before, log = _tree_sha(snap / "stage-04"), run_dir / "proxy" / "proxy.jsonl"
        log.parent.mkdir()
        tracer = Tracer(run_dir)
        agent.tracker.new_run()
        agent.tracker.check(f"replay stage {case.stage}")
        _run_stage(case.stage, area, snap, run_dir, log, agent, tracer, shim, launch, kill, sleep, poll_s,
                   stage_timeout_s, max_pauses, run_label, lambda: None)
        if _tree_sha(snap / "stage-04") != before:
            raise LeakRisk(f"replay of stage {case.stage} created or changed stage-04 candidates")
        if case.stage == 8:
            gaps = _finish(snap, log, agent, tracer, area).gaps
    if case.check == "key_paper_kept":
        entry = next((k for k in key_papers or [] if k.get("key") == case.target), case.target)
        missed = missed_key_papers(load_trace(run_dir), [entry])
        out = CaseOutcome(passed=not missed, detail=f"missed {case.target}" if missed else f"kept {case.target}")
    else:
        out = check_gaps(case, gaps)
    tmp = run_dir / "outcome.json.tmp"
    tmp.write_text(out.model_dump_json())
    os.replace(tmp, done)
    return out


def _check_arc_model(snap: Path, allowed) -> None:
    llm = (yaml.safe_load((snap / "arc_config.yaml").read_text()) or {}).get("llm") or {}
    asked = {llm.get("primary_model"), *(llm.get("fallback_models") or []), *([llm["reviewer_model"]]
                                                                            if llm.get("reviewer_model") else [])}
    if bad := sorted(str(m) for m in asked - set(allowed)):
        raise ConfigModelMismatch(f"ARC config in {snap.name} asks for {bad}, but the shim allows only "
                                  f"{sorted(allowed)} (the agent model changed since this run was prepared?)")


def _launch_watched(launch, kill, shim, poll_s, **kw) -> tuple[ExitInfo, str | None]:
    """Run one container launch while a watchdog kills it on a budget stop or a long rate-limit wait."""
    tag, stop, why = uuid.uuid4().hex[:12], threading.Event(), []
    (Path(kw["workdir"]) / "search_aborted.json").unlink(missing_ok=True)  # a stale marker from an earlier attempt (E-L4)

    def watch():
        while not stop.wait(poll_s):
            if shim.budget_hit.is_set() or shim.retry_after is not None:
                why.append("budget" if shim.budget_hit.is_set() else "pause")
                kill(tag)
                return
    w = threading.Thread(target=watch, daemon=True)
    w.start()
    try:
        info = launch(tag=tag, **kw)
    finally:
        stop.set()
        w.join()
    return info, (why[0] if why else None)


def _run_stage(stage, topic, snap, run_dir, log, agent, tracer, shim, launch, kill, sleep, poll_s, timeout_s,
               max_pauses, run_label, save_spend, reset_lessons: bool = True) -> None:
    cmd = arc_cmd(topic, stage)
    d = snap / f"stage-{stage:02d}"
    _check_arc_model(snap, shim.allowed)
    for attempt in itertools.count():
        if reset_lessons:  # False only for HARVEST_VARIANT
            _reset_lessons(snap, run_dir)
        shutil.rmtree(d, ignore_errors=True)  # a relaunch never inherits files from a killed or degraded attempt
        n0, ok0 = len(_log_entries(log)), shim.n_ok
        shim.retry_after = shim.context_error = shim.upstream_error = None
        old, agent.llm.on_call = agent.llm.on_call, tracer.llm_hook(stage)
        try:
            info, why = _launch_watched(launch, kill, shim, poll_s, cmd=cmd, workdir=snap, proxy_log_dir=log.parent,
                                        shim_port=shim._server.server_address[1], timeout_s=timeout_s,
                                        run_label=run_label)
        finally:
            agent.llm.on_call = old
            save_spend()
        if shim.budget_hit.is_set():
            agent.tracker.check(f"arc stage {stage}")  # raises with the scope that was hit
            raise BudgetExceeded(f"budget stop during arc stage {stage}")
        if shim.upstream_error is not None:  # Ollama failed under ARC: a failed stage, never ARC's fallback (D89)
            tracer.record(stage, {"topic": topic, "cmd": cmd}, {"status": "upstream_error",
                                                                "error": shim.upstream_error}, [], 0.0)
            raise ArcStageFailed(f"stage {stage}: upstream_error {shim.upstream_error} (see the host log)")
        if shim.context_error is not None:  # a call ARC sent did not fit num_ctx: the stage fails, never degrades (D88)
            tracer.record(stage, {"topic": topic, "cmd": cmd}, {"status": "context_overflow",
                                                                "error": shim.context_error}, [], 0.0)
            raise ArcStageFailed(f"stage {stage}: {shim.context_error}")
        if shim.retry_after is not None:  # any 503 in this attempt: degraded even if ARC exited 0, so relaunch
            if attempt >= max_pauses:
                raise RateLimited(f"stage {stage}: still rate limited after {max_pauses} pauses")
            sleep(shim.retry_after)
            continue
        break
    if info.returncode:
        raise ArcStageFailed(f"stage {stage} exited {info.returncode}: {info.stderr[-2000:]}")
    if stage in LLM_STAGES and shim.n_ok == ok0:  # stage 4 is search only; every other gap-finding stage prompts
        raise ArcNoLLM(f"stage {stage} finished with zero LLM calls through the shim: ARC had no model and wrote "
                       "offline placeholder output (check llm.api_key in the ARC config; E-L3)")
    calls = [{"kind": "search", "query": e["q"], "n": len(e.get("papers", [])),
              "ids": [p["id"] for p in e.get("papers", [])], "cost_usd": 0.0,
              **({"error": e["error"], "source": e.get("source")} if "error" in e else {})}
             for e in _log_entries(log)[n0:]]
    files = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    out = {"files": files, "returncode": info.returncode, "relaunches": attempt}
    if skipped := skipped_queries(snap):  # degraded retrieval: visible in the trace, not only in container stderr
        out["skipped_queries"] = skipped
    if stage == 5 and (f := d / "shortlist.jsonl").exists():  # kept papers, for screening recall (loop/evals.py)
        out["shortlist"] = [{k: r.get(k) for k in ("paper_id", "title", "doi", "arxiv_id")}
                            for r in map(json.loads, filter(str.strip, f.read_text().splitlines()))]
    tracer.record(stage, {"topic": topic, "cmd": cmd}, out, calls, 0.0)


def _finish(snap: Path, log: Path, agent: Agent, tracer: Tracer, topic: str) -> Phase1Result:
    res = _finish_gaps(snap, log, agent, tracer, topic)
    skipped = skipped_queries(snap)
    return res.model_copy(update={"skipped_queries": skipped, "degraded_retrieval": bool(skipped)})


def _finish_gaps(snap: Path, log: Path, agent: Agent, tracer: Tracer, topic: str) -> Phase1Result:
    f = snap / "stage-08" / "hypotheses.md"
    retrieved = retrieved_from_log(log)
    if not f.exists():  # nothing to parse or repair: no paid call
        return Phase1Result(gaps=[], retrieved=retrieved, parse_ok=False, status="missing")
    text = f.read_text()
    if ARC_DEFAULT_HYPOTHESES.match(text):  # ARC's template, not model output: repairing it would invent gaps
        tracer.record(8, {"topic": topic, "step": "gap_parse"}, {"status": "fallback_used", "n_gaps": 0}, [], 0.0)
        return Phase1Result(gaps=[], retrieved=retrieved, parse_ok=False, status="fallback_used")
    try:
        gaps, dropped = parse_checked(text, provider_of(agent.llm))
        return Phase1Result(gaps=gaps, retrieved=retrieved, n_dropped=dropped)
    except GapParseError:
        pass
    old, agent.llm.on_call = agent.llm.on_call, tracer.llm_hook(8)
    try:
        fixed = agent.llm.complete(REPAIR_SYSTEM, text, tag="gap-repair", use_cache=False).text
    finally:
        agent.llm.on_call = old
    try:
        gaps, dropped = parse_checked(fixed, provider_of(agent.llm))
        status = "repaired"
    except GapParseError:
        gaps, dropped, status = [], 0, "parse_failed"  # record zero gaps; never invent
    tracer.record(8, {"topic": topic, "step": "gap_repair"}, {"status": status, "n_gaps": len(gaps)}, [], 0.0)
    return Phase1Result(gaps=gaps, retrieved=retrieved, n_dropped=dropped, parse_ok=status == "repaired",
                        status=status)



# ---------------- phase 2 ----------------

# experiment runs, refinement, ARC's own result summary; every version ARC writes (stage-13*, stage-14*: runner.py
# 224, 268) plus its promoted root experiment_summary_best.json (runner.py:1430)
RESULT_DIRS = ("stage-12*", "stage-13*", "stage-14*")
RESULT_ROOT_FILES = ("experiment_summary_best.json",)
RESULT_SUFFIXES = (".json", ".csv", ".txt", ".log")


def run_full(system: str, topic: str, seed: int, run_dir: Path, *, cfg: Config | None = None,
             agent: Agent | None = None, launch=docker_launch, kill=kill_arc, sleep=time.sleep, poll_s: float = 1.0,
             stage_timeout_s: int = 3600, max_pauses: int = 20, docker=_docker, allow_empty_lessons: bool = False,
             overrides_dir: Path | None = None, config_path: Path | None = None,
             states_dir: Path | None = None) -> FullRunResult:
    """Phase 2: ARC stages 1-23 for one (system, topic, seed) through the SAME loop as run_phase1: one container
    launch per stage (the network-denied container of run_in_container; literature only through the date-filtered
    search proxy; no network option exists here), lessons reset before every launch, per-stage checkpoint and
    resume, budget watchdog and shim. Experiments (stages 10-13) therefore run with no network: a stage that needs a
    download fails, and the failure is recorded (stage_status "failed", ck["failed"] holds the stderr tail), later
    stages are "not_run", and the run is finished, never retried. A budget stop raises BudgetExceeded with the
    checkpoint saved (resumable); so does a long rate-limit (RateLimited). C's overrides apply to stages 1-8 only.
    paper_tex is stage-22/paper.tex, or None when stage 22 did not complete (its integrity rate is None)."""
    reject_dropped(system)
    if system not in ("A", "C"):
        raise ValueError(f"run_full runs A or C, not {system!r}")
    return _run_arc(system, topic, seed, run_dir, cfg, agent, launch, kill, sleep, poll_s, stage_timeout_s,
                    max_pauses, docker, allow_empty_lessons, overrides_dir, config_path, states_dir,
                    FULL_STAGE_NAMES, "full", FullRunResult, _finish_full)


def _finish_full(snap: Path, log: Path, agent: Agent, tracer: Tracer, ck: dict) -> FullRunResult:
    from navigator.integrity.bibtex import parse_bibtex  # neutral: no scoring-side module in the runner
    failed = {int(k) for k in ck.get("failed", {})}
    status = {s: "done" if s in ck["completed"] else "failed" if s in failed else "not_run" for s in FULL_STAGE_NAMES}
    d22 = snap / "stage-22"
    paper = d22 / "paper.tex" if status[22] == "done" and (d22 / "paper.tex").is_file() else None
    bib = d22 / "references.bib"
    refs = parse_bibtex(bib.read_text()) if paper and bib.is_file() else []
    dirs = sorted(d for pat in RESULT_DIRS for d in snap.glob(pat) if d.is_dir())
    files = sorted(p for d in dirs for p in d.rglob("*") if p.is_file() and p.suffix.lower() in RESULT_SUFFIXES)
    files += [snap / f for f in RESULT_ROOT_FILES if (snap / f).is_file()]
    return FullRunResult(paper_tex=paper, result_files=files, references=refs, stage_status=status,
                         retrieved=retrieved_from_log(log))
