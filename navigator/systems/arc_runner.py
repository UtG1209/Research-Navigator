"""Phase 1: run ARC stages 1-8 for one (system, topic, seed) in the locked-down container (docs/arc-hooks.md).

Layout of run_dir (one call = one run):
  checkpoint.json      completed stages and spend; a rerun skips completed stages (never re-spends them)
  result.json          the final Phase1Result; a rerun of a finished run returns it without launching anything
  trace.jsonl          one StageTrace per stage (navigator/loop/trace.py)
  proxy/proxy.jsonl    the search proxy's log of papers returned to ARC: the only source of `retrieved`
  evolution_seed/      pristine lessons copied back into the snapshot before every stage launch
  <snapshot>/          ARC's working dir, mounted as /work (snapshot_for); ARC can write only here
Each stage is its own container launch (--from-stage X --to-stage X), so ARC never runs stage 9+.

Budget and rate limits: ARC only sees HTTP errors from the shim and would keep retrying, so a watchdog thread
polls the shim. On a budget stop (shim.budget_hit) it kills the container and run_phase1 raises BudgetExceeded
with the checkpoint saved. On a long rate-limit wait (shim answered 503 + Retry-After) it kills the container,
sleeps the Retry-After and relaunches the stage from the checkpoint; the killed attempt's spend is not refunded.
"""
import itertools
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import yaml

from navigator.config.loader import Config, load_config
from navigator.isolation.container import ExitInfo, kill_arc, run_in_container
from navigator.isolation.snapshot import build_arc_config, snapshot_for
from navigator.llm import BudgetExceeded
from navigator.llm_shim import LLMShim
from navigator.loop.trace import Tracer
from navigator.systems.factory import ROOT, Agent, get_agent
from navigator.types import Gap, Paper, Phase1Result

STAGE_NAMES = {1: "TOPIC_INIT", 2: "PROBLEM_DECOMPOSE", 3: "SEARCH_STRATEGY", 4: "LITERATURE_COLLECT",
               5: "LITERATURE_SCREEN", 6: "KNOWLEDGE_EXTRACT", 7: "SYNTHESIS", 8: "HYPOTHESIS_GEN"}
# ARC prompt keys for stages 1-8; ARC silently drops unknown keys, so we refuse them (docs/arc-hooks.md 4)
OVERRIDE_KEYS = frozenset({"topic_init", "problem_decompose", "search_strategy", "literature_collect",
                           "literature_screen", "knowledge_extract", "synthesis", "hypothesis_gen"})
OVERRIDES_DIR = ROOT / "navigator/loop/overrides"
BASE_PROMPTS = Path(__file__).resolve().parent / "prompts" / "base.yaml"
MAX_GAPS = 10
REPAIR_SYSTEM = (  # frozen: one reformatting retry when stage 8 output does not parse (never invents gaps)
    "Reformat the research gaps stated in the text below into a JSON array, most important first: "
    '[{"rank": 1, "text": "..."}, ...]. At most 10 items. Use only gaps the text states; do not add, merge or '
    "invent any. If the text states no gaps, return []. Return only the JSON array.")

_RUN_LOCK = threading.Lock()  # one ARC run at a time per process (see factory.py)


class LeakRisk(RuntimeError):
    """A paper reached ARC without passing through the search proxy (rule 1). The run fails closed."""


class ArcStageFailed(RuntimeError):
    pass


class GapParseError(ValueError):
    pass


def docker_launch(cmd, workdir, *, tag, proxy_log_dir, shim_port, timeout_s) -> ExitInfo:
    return run_in_container(cmd, workdir, {}, timeout_s, tag=tag, proxy_log_dir=proxy_log_dir, shim_port=shim_port)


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


def retrieved_from_log(log: Path) -> list[Paper]:
    out: dict[str, Paper] = {}
    for e in _log_entries(log):
        for p in e["papers"]:
            out.setdefault(p["id"], Paper.model_validate(p))
    return list(out.values())


def check_no_leak(snap: Path, log: Path) -> None:
    """Every stage-04 candidate must be a paper the proxy returned (same id and title). Catches ARC's seminal
    injection, its LLM-invented candidates and its placeholder papers, whatever route they take."""
    f = snap / "stage-04" / "candidates.jsonl"
    if not f.exists():
        return
    seen = {p["id"]: p["title"] for e in _log_entries(log) for p in e["papers"]}
    for ln in f.read_text().splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        pid = row.get("paper_id") or row.get("id")
        if pid not in seen or seen[pid] != row.get("title"):
            raise LeakRisk(f"stage-04 candidate {pid!r} did not come through the search proxy")


# ---------------- config and checkpoint ----------------

def prepare_arc_config(system: str, snap: Path) -> dict:
    """Merged ARC config plus prompts: the frozen base override for all; extra_prompts from OVERRIDES_DIR for C only."""
    cfg = build_arc_config(system, snap)
    cfg.pop("navigator", None)
    (snap / "prompts").mkdir(exist_ok=True)
    shutil.copy(BASE_PROMPTS, snap / "prompts" / "base.yaml")
    extra = {}
    if system == "C":
        files = sorted(p for p in OVERRIDES_DIR.glob("*.md") if p.name != "README.md")
        if bad := [p.stem for p in files if p.stem not in OVERRIDE_KEYS]:
            raise ValueError(f"unknown ARC stage keys in {OVERRIDES_DIR}: {bad}")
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


def _open_checkpoint(system: str, topic: str, seed: int, run_dir: Path) -> dict:
    p = run_dir / "checkpoint.json"
    ident = {"system": system, "topic": topic, "seed": seed}
    if p.exists():
        ck = json.loads(p.read_text())
        if {k: ck[k] for k in ident} != ident:
            raise ValueError(f"checkpoint in {run_dir} belongs to {[ck[k] for k in ident]}, not {list(ident.values())}")
        return ck
    snap = snapshot_for(system, topic, seed, run_dir)  # raises SnapshotExists rather than reuse unknown state
    prepare_arc_config(system, snap)
    shutil.copytree(snap / "evolution", run_dir / "evolution_seed")
    ck = {**ident, "snapshot": snap.name, "completed": [], "spent_usd": 0.0}
    _save(run_dir, ck)
    return ck


def _reset_lessons(snap: Path, run_dir: Path) -> None:
    # ARC appends lessons at the end of every launch; one launch per stage would otherwise feed a run's own
    # lessons into its later stages (A must stay lessons-off, B/C must see only the frozen dev store).
    shutil.rmtree(snap / "evolution")
    shutil.copytree(run_dir / "evolution_seed", snap / "evolution")


def arc_cmd(topic: str, stage: int) -> list[str]:
    name = STAGE_NAMES[stage]
    return ["python", "-m", "navigator.systems.arc_entry", "run", "--config", "/work/arc_config.yaml",
            "--output", "/work", "--topic", topic, "--from-stage", name, "--to-stage", name,
            "--auto-approve", "--skip-preflight"]


# ---------------- run ----------------

def run_phase1(system: str, topic: str, seed: int, run_dir: Path, *, cfg: Config | None = None,
               agent: Agent | None = None, launch=docker_launch, kill=kill_arc, sleep=time.sleep,
               poll_s: float = 1.0, stage_timeout_s: int = 3600, max_pauses: int = 20) -> Phase1Result:
    cfg = cfg or load_config(ROOT / "navigator/config/base.yaml")
    agent = agent or get_agent(cfg)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (done := run_dir / "result.json").exists():
        return Phase1Result.model_validate_json(done.read_text())
    with _RUN_LOCK:
        ck = _open_checkpoint(system, topic, seed, run_dir)
        snap, log = run_dir / ck["snapshot"], run_dir / "proxy" / "proxy.jsonl"
        log.parent.mkdir(exist_ok=True)
        tracer = Tracer(run_dir)  # trims a fragment left by a crash mid-write (6a fix)
        agent.tracker.new_run()
        agent.tracker.run = ck["spent_usd"]  # per-run cap counts spend from before a resume
        shim = LLMShim(agent.llm, {cfg.agent.model}, cfg.shim.host, cfg.shim.port, max_wait_s=cfg.shim.max_wait_s)
        shim.start()
        try:
            for stage in STAGE_NAMES:
                if stage in ck["completed"]:
                    continue
                agent.tracker.check(f"arc stage {stage}")
                try:
                    _run_stage(stage, topic, snap, run_dir, log, agent, tracer, shim, launch, kill, sleep, poll_s,
                               stage_timeout_s, max_pauses)
                except BudgetExceeded:
                    ck["spent_usd"] = agent.tracker.run
                    _save(run_dir, ck)  # partial state: completed stages and the spend so far
                    raise
                check_no_leak(snap, log)
                ck["completed"].append(stage)
                ck["spent_usd"] = agent.tracker.run
                _save(run_dir, ck)
            result = _finish(snap, log, agent, tracer)
        finally:
            shim.stop()
        done.write_text(result.model_dump_json())
        return result


def _launch_watched(launch, kill, shim, poll_s, **kw) -> tuple[ExitInfo, str | None]:
    """Run one container launch while a watchdog kills it on a budget stop or a long rate-limit wait."""
    tag, stop, why = uuid.uuid4().hex[:12], threading.Event(), []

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
               max_pauses) -> None:
    cmd = arc_cmd(topic, stage)
    for attempt in itertools.count():
        _reset_lessons(snap, run_dir)
        n0 = len(_log_entries(log))
        shim.retry_after = None
        old, agent.llm.on_call = agent.llm.on_call, tracer.llm_hook(stage)
        try:
            info, why = _launch_watched(launch, kill, shim, poll_s, cmd=cmd, workdir=snap, proxy_log_dir=log.parent,
                                        shim_port=shim._server.server_address[1], timeout_s=timeout_s)
        finally:
            agent.llm.on_call = old
        if shim.budget_hit.is_set():
            agent.tracker.check(f"arc stage {stage}")  # raises with the scope that was hit
            raise BudgetExceeded(f"budget stop during arc stage {stage}")
        if shim.retry_after is not None and (why == "pause" or info.returncode):
            if attempt >= max_pauses:
                raise ArcStageFailed(f"stage {stage}: still rate limited after {max_pauses} pauses")
            sleep(shim.retry_after)
            continue
        break
    if info.returncode:
        raise ArcStageFailed(f"stage {stage} exited {info.returncode}: {info.stderr[-2000:]}")
    calls = [{"kind": "search", "query": e["q"], "n": len(e["papers"]), "ids": [p["id"] for p in e["papers"]],
              "cost_usd": 0.0} for e in _log_entries(log)[n0:]]
    d = snap / f"stage-{stage:02d}"
    files = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
    tracer.record(stage, {"topic": topic, "cmd": cmd},
                  {"files": files, "returncode": info.returncode, "relaunches": attempt}, calls, 0.0)


def _finish(snap: Path, log: Path, agent: Agent, tracer: Tracer) -> Phase1Result:
    f = snap / "stage-08" / "hypotheses.md"
    text = f.read_text() if f.exists() else ""
    try:
        gaps, dropped = parse_gaps(text)
        ok = True
    except GapParseError:
        old, agent.llm.on_call = agent.llm.on_call, tracer.llm_hook(8)
        try:
            fixed = agent.llm.complete(REPAIR_SYSTEM, text, tag="gap-repair", use_cache=False).text
        finally:
            agent.llm.on_call = old
        try:
            gaps, dropped = parse_gaps(fixed)
            ok = True
        except GapParseError:
            gaps, dropped, ok = [], 0, False  # record zero gaps; never invent
        tracer.record(8, {"step": "gap_repair"}, {"parse_ok": ok, "n_gaps": len(gaps)}, [], 0.0)
    return Phase1Result(gaps=gaps, retrieved=retrieved_from_log(log), n_dropped=dropped, parse_ok=ok)
