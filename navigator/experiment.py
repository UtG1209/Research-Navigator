"""The held-out test-topic experiment (Task 17a, spec sections 6-8 rev 2, hard rules 2, 6, 8, 9). It runs ONCE.

Systems A, S and C (C at the FROZEN round's state, read only) run phase 1 (stages 1-8) on the 10 test topics,
cfg.seeds seeds each; the post-T future pools are built; everything is scored with the FROZEN judge, threshold and
mode; null baselines are scored per topic with the same pipeline. Only this module (test_topics) and the report read
the test split; loop code never imports this module and this module never imports the orchestrator or the improver.

Layout of runs_dir/test_eval/ (runs_dir is the LOOP's runs dir: frozen_round.json and states/ live there and the
loop lock runs_dir/loop.lock is held for the whole call, so a loop and the experiment never run together):
  protocol.json                       written once after the preconditions; a resume must match it (ProtocolChanged)
  gaps/<system>/<topic>/seed<k>.json  gaps, retrieved ids, n_dropped, parse status, provenance
  arc/<system>/<topic>/seed<k>/       ARC run dirs (RealExperimentDeps)
  pools/<topic>.json                  the topic's future pool, built BEFORE any system runs from a system-independent
                                      query set (future_pool.topic_pool, the dev loop's path): queries, key terms,
                                      cap, window, sources, size
  scores/<system>/<topic>/seed<k>.json  Scores (failure_share, mean_match_penalized included), provenance
  nulls/<topic>.json                  null baselines (other-topic gaps, restate-topic gap), scored
  spend.json                          cumulative USD across invocations
  DONE.json                           written once, last; its presence refuses any rerun (TestEvalAlreadyRun)
Every file is written atomically (state.atomic_write_text; DONE.json by exclusive link). Without DONE.json the
directory is resumable per unit: a finished unit file is never recomputed, so a resume never re-spends it. A budget
stop leaves it resumable and never writes DONE.json.

Outside test_eval, the append-only attempts log REPO_ATTEMPTS_LOG (runs/experiment_attempts.jsonl under the repo
root, whatever --runs-dir is) records every start, unit start and finish, budget stop and completion. A completed
run for the same frozen state refuses any new start, even from another runs dir or after test_eval was deleted;
a unit that finished before but whose file is gone raises UnitFileMissing (no re-roll). The code version is part of
the protocol: a clean git tree for navigator/, scripts/, tests/, vendor/ (ARC), docker/ and the project files, its
HEAD, the ARC image id, and the sha256 of the scoring and runner source files.
"""
import hashlib
import json
import logging
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from navigator.experiment_deps import ExperimentDeps, MissingInput, SystemOutput
from navigator.isolation import snapshot as _snapshot
from navigator.llm import BudgetExceeded
from navigator.loop.state import (FrozenState, FrozenStateMismatch, ProtocolChanged, atomic_write_text, budget_scope,
                                  check_caps, check_protocol, load_frozen_state, loop_lock, restore_spend, save_spend,
                                  state_hash)
from navigator.loop.state import load_unit as _load, write_once as _write_once  # shared with the dev baseline
from navigator.scoring import freeze
from navigator.scoring.metrics import MIN_POOL
from navigator.scoring.null_baselines import null_gaps
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.systems.factory import ROOT, reject_dropped
from navigator.topics import loader
from navigator.topics.loader import assert_split_frozen, assert_topics_frozen, load_split, topic_area
from navigator.types import Gap, Paper, Scores

__all__ = ["run_test_experiment", "test_topics", "TestEvalAlreadyRun", "MissingInput", "ExperimentResult"]
log = logging.getLogger(__name__)
SYSTEMS = ("A", "S", "C")  # run order per (topic, seed): A first, S reads A's retrieved papers
_SPEC_EXCLUDE = {"tpm", "tpd", "rpm"}  # rate limits: operational (D53)


class TestEvalAlreadyRun(RuntimeError):
    __test__ = False  # not a pytest class


class DirtyTree(RuntimeError):
    pass


class GitUnavailable(RuntimeError):
    pass


class UnitFileMissing(RuntimeError):
    pass


REPO_ATTEMPTS_LOG = ROOT / "runs" / "experiment_attempts.jsonl"
ATTEMPTS_LOG = REPO_ATTEMPTS_LOG  # tests point this elsewhere
# vendor (ARC, a submodule: git status reports its modified content), docker and .dockerignore build the ARC image
GIT_PATHS = ("navigator", "scripts", "tests", "pyproject.toml", "uv.lock", "vendor", "docker", ".dockerignore")
SOURCE_FILES = ("scoring/metrics.py", "scoring/future_pool.py", "scoring/null_baselines.py", "scoring/judge.py",
                "scoring/matcher.py", "systems/arc_runner.py", "systems/single_prompt.py", "experiment.py",
                "experiment_deps.py", "search/timesplit.py")  # timesplit holds key_terms


def checked_git_head(root: Path, git: str = "git") -> str:
    """HEAD of the repo at root, refusing a dirty tree (tracked changes or untracked files) under GIT_PATHS.
    Fails closed: no git, not a repo, or any git error raises GitUnavailable."""
    def g(*a):
        try:
            r = subprocess.run([git, "-C", str(root), *a], capture_output=True, text=True, timeout=60, cwd=root,
                               env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")})  # B6
        except (OSError, subprocess.SubprocessError) as e:
            raise GitUnavailable(f"git could not run ({e}): the code version cannot be checked") from None
        if r.returncode:
            raise GitUnavailable(f"git {a[0]} failed in {root}: {r.stderr.strip()[:300]}")
        return r.stdout
    head = g("rev-parse", "HEAD").strip()
    if dirty := g("status", "--porcelain", "--untracked-files=all", "--", *GIT_PATHS).strip():
        raise DirtyTree(f"uncommitted changes; commit them before the test experiment:\n{dirty[:2000]}")
    return head


def git_head() -> str:
    return checked_git_head(ROOT)


# ---------------- attempts log ----------------

def _log_rows() -> list[dict]:
    f = Path(ATTEMPTS_LOG)
    if not f.exists():
        return []
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]  # a torn last line fails closed


def repair_attempts_log(path: Path | None = None, out=print) -> str | None:
    """Truncate ONLY a final incomplete line (no trailing newline and not valid JSON) of the attempts log, after
    printing it; returns that line, or None when there is nothing to repair. Refuses (ValueError) if any other line
    is unparseable: those are not a torn append, and the log is never rewritten otherwise."""
    f = Path(path if path is not None else ATTEMPTS_LOG)
    if not f.exists():
        return None
    data = f.read_bytes()
    cut = data.rfind(b"\n") + 1  # 0 when there is no newline at all
    complete, tail = data[:cut], data[cut:]
    for i, ln in enumerate(complete.decode("utf-8", "replace").splitlines()):
        if ln.strip():
            try:
                json.loads(ln)
            except ValueError:
                raise ValueError(f"{f} line {i + 1} is unparseable and is not the last line: not repaired") from None
    if not tail.strip():
        return None
    try:
        json.loads(tail)
        return None  # a complete record that only lacks its newline: nothing torn
    except ValueError:
        pass
    line = tail.decode("utf-8", "replace")
    out(f"truncating the torn last line of {f}: {line!r}")
    with f.open("r+b") as fh:
        fh.truncate(cut)
        fh.flush()
        os.fsync(fh.fileno())
    return line


def _append(row: dict) -> None:
    f = Path(ATTEMPTS_LOG)
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a") as fh:  # append only, never rewritten
        fh.write(json.dumps({"timestamp": _now(), "pid": os.getpid(), **row}) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def test_topics() -> list[str]:
    """The 10 held-out test topics. The ONLY place outside the report that reads the split's test list."""
    return list(load_split().test)


test_topics.__test__ = False  # not a pytest test


@dataclass
class ExperimentResult:
    out: Path
    done: dict | None = None
    stop_reason: str | None = None
    stop_scope: str | None = None
    units_run: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _refuse_done(out: Path) -> None:
    if (out / "DONE.json").exists():
        raise TestEvalAlreadyRun(f"{out / 'DONE.json'} exists: the test experiment has run; it is never rerun")


def _order(systems, seeds: int, cfg) -> list[str]:
    for s in systems or ():
        reject_dropped(s)
    if not systems or len(set(systems)) != len(systems) or not set(systems) <= set(SYSTEMS):
        raise ValueError(f"systems must be distinct members of {SYSTEMS}, got {systems!r}")
    if "A" not in systems:
        raise ValueError("A must run: S reads A's retrieved papers (the future pools are system-independent, D57)")
    if type(seeds) is not int or seeds != cfg.seeds:
        raise ValueError(f"seeds must equal cfg.seeds ({cfg.seeds}): the same seeds for every system, got {seeds!r}")
    return [s for s in SYSTEMS if s in systems]


def _frozen_files(runs_dir: Path) -> tuple[dict, list[Path]]:
    """The frozen-round record and the files the protocol hashes; MissingInput names the first one absent."""
    fr = runs_dir / "frozen_round.json"
    for p in (freeze.FROZEN_PATH, fr):
        if not Path(p).exists():
            raise MissingInput(f"{p} missing: freeze the judge (Task 12) and the loop (frozen_round.json) first")
    rec = json.loads(fr.read_text())
    st = runs_dir / "states" / f"round-{rec['round']}" / "state.json"
    if not st.exists():
        raise MissingInput(f"{st} missing: the frozen round's state snapshot is gone")
    return rec, [Path(freeze.FROZEN_PATH), fr, st]


def _protocol(deps: ExperimentDeps, runs_dir: Path, rec: dict, topics: list[str], seeds: list[int],
              order: list[str], head: str) -> dict:
    cfg = deps.cfg
    return {**deps.protocol(), "git_head": head,
            "source_sha256": {f"navigator/{r}": _sha(ROOT / "navigator" / r) for r in SOURCE_FILES},
            "frozen_json_sha256": _sha(freeze.FROZEN_PATH),
            "frozen_round_sha256": _sha(runs_dir / "frozen_round.json"), "frozen_round": rec["round"],
            "frozen_state_sha256": rec["sha256"],
            "agent": cfg.agent.model_dump(mode="json", exclude=_SPEC_EXCLUDE),
            "judge": cfg.judge.model_dump(mode="json", exclude=_SPEC_EXCLUDE),
            "seeds": seeds, "topics": topics, "systems": order, "T": cfg.T.isoformat(),
            "scoring_date": cfg.scoring_date.isoformat(), "split_sha256": _sha(loader.SPLIT_PATH)}


def _preconditions(deps: ExperimentDeps, runs_dir: Path, order: list[str]) -> FrozenState:
    """Every free check, failing closed before any spend; none can be relaxed (no allow-empty, no dry mode)."""
    assert_split_frozen()
    assert_topics_frozen()
    deps.judge_frozen()
    state = load_frozen_state(runs_dir)  # verifies the snapshot hash and recomputes the dev-only selection
    if "C" in order and not _snapshot.has_frozen_store():
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} has no lessons; C would not start from the frozen dev store")
    check_caps(deps.spend.budgets)
    return state


def run_test_experiment(deps: ExperimentDeps, *, runs_dir: Path, seeds: int = 3,
                        systems: tuple[str, ...] = ("A", "C", "S"), break_lock: bool = False) -> ExperimentResult:
    runs_dir = Path(runs_dir)
    out = runs_dir / "test_eval"
    order = _order(systems, seeds, deps.cfg)
    _refuse_done(out)
    with loop_lock(runs_dir, break_lock):
        _refuse_done(out)
        topics, seed_list = test_topics(), list(range(seeds))
        head = git_head()  # DirtyTree / GitUnavailable: fail closed
        rec, _ = _frozen_files(runs_dir)
        rows = [r for r in _log_rows() if r.get("frozen_state_sha256") == rec["sha256"]]
        if any(r.get("event") == "done" for r in rows):
            raise TestEvalAlreadyRun(f"the attempts log {ATTEMPTS_LOG} records a completed test experiment for "
                                     f"frozen state {rec['sha256'][:12]}: it is never rerun")
        proto = _protocol(deps, runs_dir, rec, topics, seed_list, order, head)
        check_protocol(out / "protocol.json", proto, write=False)  # a refused resume spends nothing
        state = _preconditions(deps, runs_dir, order)
        ph = check_protocol(out / "protocol.json", proto)
        base = {"frozen_state_sha256": state.sha256, "protocol_hash": ph, "git_head": head}
        _append({"event": "start", "runs_dir": str(runs_dir), **base})
        finished = {r["key"] for r in rows if r.get("event") == "unit_finish"}
        return _run(deps, out, ph, proto, state, topics, seed_list, order, base, finished)


@dataclass
class _Ctx:
    deps: ExperimentDeps
    out: Path
    ph: str
    proto: dict
    state: FrozenState
    topics: list[str]
    seeds: list[int]
    order: list[str]
    base: dict
    finished: set
    units_run: int = 0


def _begin(c: _Ctx, f: Path, kind: str, system: str | None, t: str, k: int | None) -> dict:
    """Log a unit start; a unit the log shows FINISHED whose file is gone is a re-roll attempt: UnitFileMissing."""
    key = f"{kind}/{system}/{t}/{k}"
    if key in c.finished:
        _append({"event": "unit_file_missing", "kind": kind, "system": system, "topic": t, "seed": k, "key": key,
                 **c.base})  # the report flags it NOT CLEAN
        raise UnitFileMissing(f"{f} is missing but the attempts log records unit {key} as finished: a deleted "
                              "result is never recomputed")
    ident = {"kind": kind, "system": system, "topic": t, "seed": k, "key": key, **c.base}
    _append({"event": "unit_start", **ident})
    return ident


def _end(c: _Ctx, ident: dict) -> None:
    _append({**ident, "event": "unit_finish"})
    c.finished.add(ident["key"])


def _provenance(c: _Ctx, started: str, cost0: float, tokens: int | None, **ident) -> dict:
    cfg = c.deps.cfg
    return {**ident, "agent_model": f"{cfg.agent.provider}/{cfg.agent.model}",
            "judge_model": f"{cfg.judge.provider}/{cfg.judge.model}",
            "prompts": {k: v for k, v in c.proto.items() if "prompt" in k}, "protocol_hash": c.ph,
            "frozen_state_sha256": c.state.sha256, "started": started, "ended": _now(), "tokens": tokens,
            "cost_usd": c.deps.spend.total - cost0}


def _system_unit(c: _Ctx, system: str, t: str, k: int) -> None:
    f = c.out / "gaps" / system / t / f"seed{k}.json"
    if _load(f) is not None:
        return
    lg = _begin(c, f, "gaps", system, t, k)
    c.deps.spend.new_run()  # every unit has the same per-run cap
    started, cost0 = _now(), c.deps.spend.total
    o: SystemOutput = c.deps.run_system(system, t, topic_area(t), k, c.state)
    ident = {"system": system, "topic": t, "seed": k}
    atomic_write_text(f, json.dumps({**ident, **o.model_dump(mode="json", exclude={"tokens"}),
                                     "provenance": _provenance(c, started, cost0, o.tokens, **ident)}, indent=2))
    _end(c, lg)
    c.units_run += 1


def _gaps(c: _Ctx, system: str, t: str, k: int) -> list[Gap]:
    rec = _load(c.out / "gaps" / system / t / f"seed{k}.json")
    if rec is None:
        raise MissingInput(f"gaps of {system}/{t}/seed{k} missing")
    return [Gap.model_validate(g) for g in rec["gaps"]]


def _pool(c: _Ctx, t: str) -> list[Paper]:
    f = c.out / "pools" / f"{t}.json"
    if (rec := _load(f)) is not None:
        return [Paper.model_validate(p) for p in rec["papers"]]
    lg = _begin(c, f, "pool", None, t, None)
    c.deps.spend.new_run()
    pool, meta = c.deps.build_pool(t)
    atomic_write_text(f, json.dumps({"topic": t, **meta, "size": len(pool), "excluded": len(pool) < MIN_POOL,
                                     "papers": [p.model_dump(mode="json") for p in pool], "created": _now()}))
    _end(c, lg)
    return pool


def _excluded(n_gaps: int, pool: list[Paper]) -> Scores:
    return Scores(n_gaps=n_gaps, n_failed=0, excluded=True,
                  excluded_reason=f"future pool has {len(pool)} papers (< {MIN_POOL})")


def _scored(c: _Ctx, t: str, gaps: list[Gap], pools: dict[str, list[Paper]]) -> tuple[Scores, int | None]:
    """(Scores, judge tokens). A topic whose pool is under MIN_POOL is excluded with no judge call at all."""
    if len(pools[t]) < MIN_POOL:
        return _excluded(len(gaps), pools[t]), 0
    c.deps.spend.new_run()  # scoring is not charged to an ARC run's per-run bucket
    llm, tok = c.deps.judge_llm, [0]
    old = llm.on_call

    def count(tag, comp, cached):
        tok[0] += 0 if cached else comp.input_tokens + comp.output_tokens
        if old:
            old(tag, comp, cached)
    llm.on_call = count
    try:
        return c.deps.score(t, gaps, pools), tok[0]
    finally:
        llm.on_call = old


def _score_unit(c: _Ctx, system: str, t: str, k: int, pools) -> None:
    f = c.out / "scores" / system / t / f"seed{k}.json"
    if _load(f) is not None:
        return
    lg = _begin(c, f, "scores", system, t, k)
    started, cost0 = _now(), c.deps.spend.total
    sc, tok = _scored(c, t, _gaps(c, system, t, k), pools)
    ident = {"system": system, "topic": t, "seed": k}
    atomic_write_text(f, json.dumps({**ident, "scores": sc.model_dump(mode="json"),
                                     "specificity_pools_excluded": sorted(x for x, p in pools.items()
                                                                          if x != t and len(p) < MIN_POOL),
                                     "provenance": _provenance(c, started, cost0, tok, **ident)}, indent=2))
    _end(c, lg)


def _null_unit(c: _Ctx, i: int, t: str, pools) -> None:
    """Null baselines of topic t, scored against t's pool: (a) A's seed-0 gaps of the next test topic in split order
    (cyclic) whose A seed-0 run produced gaps (None and no gaps if no other topic has any), (b) one gap restating
    t's area name (assistant call on the source of (a), decisions.md)."""
    f = c.out / "nulls" / f"{t}.json"
    if _load(f) is not None:
        return
    other, other_gaps = None, []
    for j in range(1, len(c.topics)):
        cand = c.topics[(i + j) % len(c.topics)]
        if g := _gaps(c, "A", cand, 0):
            other, other_gaps = cand, g
            break
    lg = _begin(c, f, "null", None, t, None)
    ng = null_gaps(topic_area(t), other_gaps)
    started, cost0, tokens, rec = _now(), c.deps.spend.total, 0, {}
    for name in ("other_topic", "restate_topic"):
        sc, tok = _scored(c, t, ng[name], pools)
        rec[name], tokens = sc.model_dump(mode="json"), tokens + (tok or 0)
    atomic_write_text(f, json.dumps({"topic": t, "other_topic_source": {"topic": other, "system": "A", "seed": 0},
                                     **rec, "gaps": {k: [g.model_dump() for g in v] for k, v in ng.items()},
                                     "provenance": _provenance(c, started, cost0, tokens, topic=t)}, indent=2))
    _end(c, lg)


def _run(deps, out, ph, proto, state, topics, seeds, order, base, finished) -> ExperimentResult:
    c = _Ctx(deps, out, ph, proto, state, topics, seeds, order, base, set(finished))
    res = ExperimentResult(out=out)
    started = _now()
    restore_spend(deps.spend, out)  # the total cap holds across resumes
    try:
        deps.spend.new_round()  # one invocation is one round for the per-round cap (assistant call)
        deps.spend.new_run()
        if (g := deps.guards()) is not None:  # the only spending precondition, last; a cap hit: clean budget stop
            _append({"event": "guards", "guards": [r.model_dump(mode="json") for r in g], **base})  # report
        pools = {t: _pool(c, t) for t in topics}  # BEFORE any system runs: system-independent, shared by all
        for t in topics:
            for k in seeds:
                for s in order:  # A before S for the same (topic, seed)
                    _system_unit(c, s, t, k)
        for t in topics:
            for s in order:
                for k in seeds:
                    _score_unit(c, s, t, k, pools)
        for i, t in enumerate(topics):
            _null_unit(c, i, t, pools)
        if state_hash(state.overrides_dir, state.config_path) != state.sha256:
            raise FrozenStateMismatch("the frozen state changed during the test experiment")
        _reverify(c)  # B5: the code the protocol recorded is still the code on disk, else no DONE.json
        res.done = _done(c, pools, started)
        _append({"event": "done", **base})
    except BudgetExceeded as e:  # resumable; DONE.json is never written on a budget stop
        res.stop_reason, res.stop_scope = "budget", budget_scope(e)
        log.warning("test experiment stopped by the %s spend cap: %s", res.stop_scope, e)
        _append({"event": "budget_stop", "scope": res.stop_scope, **base})
    finally:
        save_spend(deps.spend, out)
        res.units_run = c.units_run
    return res


def _reverify(c: _Ctx) -> None:
    """Just before DONE.json: the tree is still clean, HEAD and the source-file sha256s still those of the protocol.
    Any change since the start raises ProtocolChanged (logged) and DONE.json is not written."""
    try:
        head = git_head()
    except (DirtyTree, GitUnavailable) as e:
        why = f"the git tree can no longer be verified as at the start ({type(e).__name__}: {e})"
    else:
        src = {f"navigator/{r}": _sha(ROOT / "navigator" / r) for r in SOURCE_FILES}
        changed = sorted(k for k in src if src[k] != c.proto["source_sha256"].get(k))
        why = (f"git HEAD moved from {c.proto['git_head']} to {head}" if head != c.proto["git_head"] else
               f"source files changed: {changed}" if changed else None)
    if why:
        _append({"event": "protocol_changed", "reason": why[:500], **c.base})
        raise ProtocolChanged(f"{why}: the test experiment is not marked done (no DONE.json)")


def _done(c: _Ctx, pools: dict[str, list[Paper]], started: str) -> dict:
    n = len(c.order) * len(c.topics) * len(c.seeds)
    proto_created = datetime.fromtimestamp((c.out / "protocol.json").stat().st_mtime, timezone.utc).isoformat()
    rec = {"protocol_hash": c.ph, "frozen_round": c.proto["frozen_round"], "frozen_state_sha256": c.state.sha256,
           "systems": c.order, "topics": c.topics, "seeds": c.seeds,
           "counts": {"gap_units": n, "score_units": n, "pools": len(pools), "null_units": len(c.topics)},
           "pool_sizes": {t: len(p) for t, p in pools.items()},
           "excluded_topics": [t for t in c.topics if len(pools[t]) < MIN_POOL],
           "spend_total_usd": c.deps.spend.total, "protocol_written": proto_created, "started": started,
           "finished": _now()}
    _write_once(c.out / "DONE.json", rec)
    return rec
