"""The frozen dev_seed lessons store for B and C (Task 19, decisions.md D61). Run by the user, never by the loop or
the experiment (python -m navigator.devbaseline build-lessons).

How lessons arise (verified in vendor researchclaw/pipeline/runner.py and evolution.py): after its stage loop (also
with --to-stage) ARC calls extract_lessons(results) and appends them to <run>/evolution/lessons.jsonl. For stages 1-8
these are failure, block and decision notes, not lessons about gap quality, so B may stay close to A: the manifest
and the summary say how many lessons there are and of which kind. Each (dev topic, seed) is one run of the A_harvest
variant (arc_runner.HARVEST_VARIANT: lessons on, per-launch reset off), whose store is copied out after the run.

Layout of <loop dir>/dev_seed_harvest/ (loop dir = runs_dir, or runs_dir/dry in a dry run):
  protocol.json                 written once, compared on resume (ProtocolChanged)
  arc/<topic>/seed<k>/          the A_harvest run dirs
  harvested/<topic>/seed<k>/    the run's lessons.jsonl, copied by run_phase1
  units/<topic>/seed<k>.json    written atomically when the run ended (ok or stage_failed): never re-run
  spend.json                    cumulative USD
The store (out_dir, default navigator/lessons/dev_seed/; in a dry run always <runs_dir>/dry/lessons/dev_seed/):
  lessons.jsonl   ARC's EvolutionStore format, one LessonEntry.to_dict() per line (json.dumps, ensure_ascii=False);
                  written once, read-only (chmod a-w). snapshot_for copies every *.jsonl here into B and C snapshots.
  MANIFEST.json   counts, source topics, seeds, store sha256, ARC commit, config hash, provenance per store line
                  (not .jsonl: it never reaches ARC).
"""
import hashlib
import json
import logging
import stat
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from navigator.isolation import snapshot as _snapshot
from navigator.llm import BudgetExceeded
from navigator.loop.state import (atomic_write_text, budget_scope, check_caps, check_protocol, loop_dir, loop_lock,
                                  protocol_hash, restore_spend, save_spend)
from navigator.systems.arc_runner import HARVEST_VARIANT, ArcStageFailed
from navigator.topics.loader import TopicNotAllowed, allowed_topic_set, topic_area

log = logging.getLogger(__name__)
# vendor researchclaw/evolution.py LessonEntry, in field order (no import: researchclaw is not installed on the host;
# tests/test_devbaseline.py checks the names against the vendor source)
LESSON_FIELDS = ("stage_name", "stage_num", "category", "severity", "description", "timestamp", "run_id")
SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}


class LessonsStoreExists(FileExistsError):
    pass


class NoLessonsHarvested(RuntimeError):
    pass


class LessonProvenanceError(RuntimeError):
    pass


@dataclass
class LessonsReport:
    store: Path | None = None
    manifest: Path | None = None
    n_lessons: int = 0
    by_category: dict = field(default_factory=dict)
    source_topics: list = field(default_factory=list)
    summary: str = ""
    stop_reason: str | None = None
    stop_scope: str | None = None
    units_run: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalise(rec: dict) -> dict:
    """The record exactly as LessonEntry.from_dict(...).to_dict() would give it."""
    defaults = {"stage_name": "", "stage_num": 0, "category": "pipeline", "severity": "info", "description": "",
                "timestamp": "", "run_id": ""}
    out = {k: str(rec.get(k, defaults[k])) for k in LESSON_FIELDS}
    out["stage_num"] = int(rec.get("stage_num", 0))
    return out


def read_harvest(path: Path) -> list[dict]:
    """Lessons of one harvested store; lines ARC's own loader would skip (bad JSON) are skipped and logged."""
    if not Path(path).exists():
        return []
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(normalise(json.loads(ln)))
            except (ValueError, TypeError) as e:
                log.warning("skipping an unreadable lesson line in %s: %s", path, e)
    return out


def _content(rec: dict) -> tuple:
    return tuple(rec[k] for k in LESSON_FIELDS if k not in ("timestamp", "run_id"))


def merge(harvests: list[tuple[dict, list[dict]]]) -> list[tuple[dict, list[dict]]]:
    """De-duplicate lessons with identical content (every field but timestamp and run_id, which only say when and
    in which ARC launch it was written): the newest copy is kept, the provenance of all copies is merged."""
    by: dict[tuple, tuple[dict, list[dict]]] = {}
    for src, recs in harvests:
        for r in recs:
            prov = {**src, "arc_run_id": r["run_id"]}
            k = _content(r)
            if k not in by:
                by[k] = (r, [prov])
            else:
                old, provs = by[k]
                by[k] = (r if r["timestamp"] > old["timestamp"] else old, provs + [prov])
    return list(by.values())


def check_provenance(entries: list[tuple[dict, list[dict]]], allowed: frozenset[str]) -> None:
    """Every lesson needs at least one source, and every source must be an allowed (dev) topic run."""
    for rec, provs in entries:
        if not provs:
            raise LessonProvenanceError(f"lesson {rec.get('description', '')[:80]!r} has no provenance")
        for p in provs:
            if p.get("topic") not in allowed or not isinstance(p.get("seed"), int) or not p.get("run"):
                raise LessonProvenanceError(f"lesson {rec.get('description', '')[:80]!r} has a source outside the "
                                            f"dev topics or an incomplete provenance: {p}")


def cap(entries: list[tuple[dict, list[dict]]], max_lessons: int) -> list[tuple[dict, list[dict]]]:
    """Highest severity first, then newest, then stage and description (total order): the first max_lessons."""
    out = sorted(entries, key=lambda e: (e[0]["stage_num"], e[0]["description"], e[0]["category"]))
    out.sort(key=lambda e: e[0]["timestamp"], reverse=True)
    out.sort(key=lambda e: SEVERITY_ORDER.get(e[0]["severity"], len(SEVERITY_ORDER)))
    return out[:max_lessons]


def _nonempty_store(out_dir: Path) -> list[Path]:
    return [f for f in Path(out_dir).glob("*.jsonl") if f.stat().st_size > 0]


def _check_topics(dev_topics: list[str], dry_run: bool) -> list[str]:
    allowed = allowed_topic_set(dry_run) - (allowed_topic_set(False) if dry_run else frozenset())
    if not dev_topics or len(set(dev_topics)) != len(dev_topics):
        raise ValueError("dev_topics must be a non-empty list of distinct topic ids")
    if bad := sorted(set(dev_topics) - allowed):
        raise TopicNotAllowed(f"{'dry' if dry_run else 'dev'} topics only; refused: {bad}")
    return list(dev_topics)


def _check_seeds(seeds: list[int]) -> list[int]:
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(k) is int and k >= 0 for k in seeds):
        raise ValueError(f"seeds must be distinct non-negative ints, got {seeds!r}")
    return list(seeds)


def build_dev_seed(deps, *, dev_topics: list[str], seeds: list[int], out_dir: Path | None = None, runs_dir: Path,
                   dry_run: bool = False, break_lock: bool = False) -> LessonsReport:
    """deps: cfg, spend, protocol(), arc_commit(), guards(), run_a_harvest(topic_id, area, seed, run_dir, harvest_dir).
    Every check runs before any spend; the leak guards (they spend) are the last precondition before the first unit,
    also in a dry run. A budget stop returns a report with stop_reason and stays resumable."""
    topics, seeds = _check_topics(dev_topics, dry_run), _check_seeds(seeds)
    base = loop_dir(Path(runs_dir), dry_run)
    dry_out = base / "lessons" / "dev_seed"
    if dry_run and out_dir is not None and Path(out_dir) != dry_out:
        raise ValueError(f"a dry build writes only under {base}: out_dir must be omitted or {dry_out}")
    out_dir = dry_out if dry_run else Path(out_dir if out_dir is not None else _snapshot.DEV_SEED)
    max_lessons = deps.cfg.lessons.max_lessons
    work = base / "dev_seed_harvest"
    with loop_lock(base, break_lock):
        if _nonempty_store(out_dir):
            raise LessonsStoreExists(f"{out_dir} already holds a lessons store; it is written once and never "
                                     "rebuilt (decisions.md D61)")
        proto = {**deps.protocol(), "variant": HARVEST_VARIANT, "topics": topics, "seeds": seeds,
                 "dry_run": dry_run, "max_lessons": max_lessons, "arc_commit": deps.arc_commit()}
        check_protocol(work / "protocol.json", proto, write=False)
        check_caps(deps.spend.budgets)
        ph = check_protocol(work / "protocol.json", proto)
        rep = LessonsReport()
        restore_spend(deps.spend, work)
        try:
            deps.spend.new_round()
            deps.spend.new_run()
            guards = [g.model_dump(mode="json") for g in deps.guards() or []]
            for t in topics:
                for k in seeds:
                    rep.units_run += _harvest_unit(deps, work, t, k)
        except BudgetExceeded as e:  # resumable: finished units are never re-run, the store is not written
            rep.stop_reason, rep.stop_scope = "budget", budget_scope(e)
            log.warning("dev_seed harvest stopped by the %s spend cap: %s", rep.stop_scope, e)
            return rep
        finally:
            save_spend(deps.spend, work)
        return _write(rep, work, out_dir, topics, seeds, frozenset(topics), max_lessons, ph, deps, dry_run, guards)


def _harvest_unit(deps, work: Path, t: str, k: int) -> int:
    f = work / "units" / t / f"seed{k}.json"
    if f.exists():
        return 0
    deps.spend.new_run()
    rec = {"topic": t, "seed": k, "status": "ok", "error": None, "started": _now()}
    try:
        deps.run_a_harvest(t, topic_area(t), k, work / "arc" / t / f"seed{k}", work / "harvested" / t / f"seed{k}")
    except ArcStageFailed as e:  # ARC writes its failure lessons after the stage loop: they are what B learns from
        rec.update(status="stage_failed", error=str(e)[:500])
        log.warning("A_harvest run %s seed %d: a stage failed; its lessons are kept: %s", t, k, e)
    rec["ended"] = _now()
    atomic_write_text(f, json.dumps(rec, indent=2))
    return 1


def _write(rep, work, out_dir, topics, seeds, allowed, max_lessons, ph, deps, dry_run, guards) -> LessonsReport:
    harvests, units = [], {}
    for t in topics:
        for k in seeds:
            units[f"{t}/seed{k}"] = json.loads((work / "units" / t / f"seed{k}.json").read_text())
            recs = read_harvest(work / "harvested" / t / f"seed{k}" / "lessons.jsonl")
            harvests.append(({"topic": t, "seed": k, "run": f"{t}/seed{k}"}, recs))
    n_harvested = sum(len(r) for _, r in harvests)
    merged = merge(harvests)
    check_provenance(merged, allowed)
    kept = cap(merged, max_lessons)
    if not kept:
        raise NoLessonsHarvested(
            f"ARC extracted 0 lessons from {len(units)} A_harvest runs on {len(topics)} topics. B would equal A: "
            "for stages 1-8 ARC writes lessons only for failed or blocked stages and research decisions. No store "
            "was written. Options (team decision, record it in decisions.md): (1) run more seeds; (2) keep B and "
            "report it as identical to A; (3) drop B from the comparison and say why; (4) define another, "
            "pre-registered lessons source.")
    out_dir.mkdir(parents=True, exist_ok=True)
    store, manifest = out_dir / "lessons.jsonl", out_dir / "MANIFEST.json"
    atomic_write_text(store, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r, _ in kept))
    rows = [r for r, _ in kept]
    by_cat = dict(sorted(Counter(r["category"] for r in rows).items()))
    src = sorted({p["topic"] for _, provs in kept for p in provs})
    proto = json.loads((work / "protocol.json").read_text())
    man = {"lessons_file": store.name, "n_lessons": len(rows), "n_harvested": n_harvested,
           "n_after_dedup": len(merged), "max_lessons": max_lessons, "cap_rule": "severity, then newest, then "
           "stage and description", "by_category": by_cat,
           "by_severity": dict(sorted(Counter(r["severity"] for r in rows).items())),
           "source_topics": src, "seeds": seeds, "topics_run": topics, "dry_run": dry_run,
           "store_sha256": hashlib.sha256(store.read_bytes()).hexdigest(), "arc_commit": proto["arc_commit"],
           "config_hash": proto.get("base_yaml_scientific_sha256") or protocol_hash(proto), "protocol_hash": ph,
           "variant": HARVEST_VARIANT, "created": _now(), "units": units, "guards": guards,
           "provenance": [provs for _, provs in kept]}
    atomic_write_text(manifest, json.dumps(man, indent=2))
    for f in (store, manifest):  # read-only: the store is frozen (commit it; never edit it)
        f.chmod(f.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    rep.store, rep.manifest, rep.n_lessons, rep.by_category, rep.source_topics = store, manifest, len(rows), by_cat, src
    rep.summary = (f"dev_seed store: {len(rows)} lessons ({n_harvested} harvested, {len(merged)} after removing "
                   f"duplicates, cap {max_lessons}); categories {by_cat}; from topics {', '.join(src)}; "
                   f"written to {store} (read-only).")
    log.info(rep.summary)
    print(rep.summary)
    if set(by_cat) <= {"pipeline", "system"}:
        print("note: every lesson is a pipeline or system note, not a research lesson; B may stay close to A.")
    return rep
