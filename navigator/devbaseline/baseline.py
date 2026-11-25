"""Dev baseline of S, A and B and the labeling inputs built from it (Task 19, decisions.md D62). Run by the user
before hand labeling (python -m navigator.devbaseline run-baseline / export-labeling-inputs), never by the loop or
the experiment. Dev topics only (dry topics only in a dry run); the test split is never read.

Layout of <loop dir>/dev_baseline/ (loop dir = runs_dir, or runs_dir/dry in a dry run); the loop lock of the loop
dir is held for the whole call, so the baseline never runs beside the loop or the experiment:
  protocol.json                         written once, compared on resume (ProtocolChanged)
  pools/<topic>.json                    the topic's future pool, built first through future_pool.topic_pool
  gaps/<system>/<topic>/seed<k>.json    SystemOutput of the run (A before S for the same topic and seed)
  arc/<system>/<topic>/seed<k>/         ARC run dirs (real deps)
  scores/<system>/<topic>/seed<k>.json  per gap: {paper_id: judge score} over its top-K matcher shortlist
  spend.json, DONE.json                 DONE.json (exclusive create) carries the judge prompt version and sha256
Unit files are atomic and never recomputed, so a resume never re-spends a unit; a budget stop leaves the dir
resumable. A finished baseline is re-run only with new_baseline=True, which renames the dir to
dev_baseline.archived-<UTC time> (never deleted).

The judge here runs with the CURRENT, not yet frozen, prompt and mode: require_frozen=False. That is the ONE
exception in non-test code (UNFROZEN_JUDGE_EXCEPTION); the export records the prompt sha256 so make-pairs refuses
inputs scored under another prompt (labeling.make_pairs.assert_inputs_match_prompt).
"""
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from navigator.experiment_deps import MissingInput
from navigator.isolation import snapshot as _snapshot
from navigator.llm import BudgetExceeded
from navigator.loop.state import (atomic_write_text, budget_scope, check_caps, check_protocol, load_unit,
                                  loop_dir, loop_lock, restore_spend, save_spend, write_once)
from navigator.scoring import freeze, future_pool, metrics
from navigator.scoring.judge import PROMPT_PATH, PROMPT_VERSION
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.topics.loader import TopicNotAllowed, allowed_topic_set, topic_area
from navigator.types import Gap, Paper

log = logging.getLogger(__name__)
K = metrics.K
SYSTEMS = ("A", "S", "B")  # run order per (topic, seed): A first, S reads A's retrieved papers; never C
JUDGE_MODE = "array"
# LOUD: the only non-test code allowed to score with an unfrozen judge (tests/test_devbaseline.py checks it)
UNFROZEN_JUDGE_EXCEPTION = ("dev baseline for the hand-labeling inputs (decisions.md D62): the ONLY non-test caller "
                            "of the judge with require_frozen=False")


class BaselineAlreadyDone(RuntimeError):
    pass


class LabelingInputError(ValueError):
    pass


class UnfinishedBaseline(RuntimeError):
    pass


@dataclass
class BaselineReport:
    out: Path
    done: dict | None = None
    stop_reason: str | None = None
    stop_scope: str | None = None
    units_run: int = 0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def prompt_sha256() -> str:
    return hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()


def _contract(deps) -> dict:
    """judge.py sha256 and the judge provider/model that score this baseline (final review I1)."""
    spec = deps.judge_llm.spec
    return freeze.judge_contract(spec.provider, spec.model)


def _topics(dev_topics: list[str], dry_run: bool) -> list[str]:
    allowed = allowed_topic_set(dry_run) - (allowed_topic_set(False) if dry_run else frozenset())
    if not dev_topics or len(set(dev_topics)) != len(dev_topics):
        raise ValueError("dev_topics must be a non-empty list of distinct topic ids")
    if bad := sorted(set(dev_topics) - allowed):
        raise TopicNotAllowed(f"{'dry' if dry_run else 'dev'} topics only; refused: {bad}")
    return list(dev_topics)


def _order(systems) -> list[str]:
    if not systems or len(set(systems)) != len(systems) or not set(systems) <= set(SYSTEMS):
        raise ValueError(f"systems must be distinct members of {SYSTEMS} (never C), got {systems!r}")
    if "A" not in systems:
        raise ValueError("A must run: S reads A's retrieved papers of the same topic and seed")
    return [s for s in SYSTEMS if s in systems]


def run_dev_baseline(deps, *, dev_topics: list[str], seeds: list[int], systems=("A", "B", "S"), runs_dir: Path,
                     dry_run: bool = False, new_baseline: bool = False, archive_unfinished: bool = False,
                     break_lock: bool = False) -> BaselineReport:
    """deps: cfg, spend, judge_llm, embedder, future, past, protocol(), guards(), run_system(system, topic, area,
    seed, None). Order: arguments, frozen store, lock, archive rule, DONE, protocol (compare), caps, protocol
    (write), spend restored, then the leak guards (they spend; the last precondition, also in a dry run), then units.
    new_baseline archives a FINISHED baseline only; an unfinished one raises UnfinishedBaseline unless
    archive_unfinished (which archives it, finished or not). Nothing is ever deleted."""
    topics, order = _topics(dev_topics, dry_run), _order(systems)
    if not seeds or len(set(seeds)) != len(seeds) or not all(type(k) is int and k >= 0 for k in seeds):
        raise ValueError(f"seeds must be distinct non-negative ints, got {seeds!r}")
    seeds = list(seeds)
    if "B" in order and not dry_run and not _snapshot.has_frozen_store():
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} holds no frozen store (lessons.jsonl and MANIFEST.json): run "
                                "build-lessons first; B would equal A")
    base = loop_dir(Path(runs_dir), dry_run)
    out = base / "dev_baseline"
    with loop_lock(base, break_lock):
        finished = (out / "DONE.json").exists()
        if new_baseline and out.exists() and not finished and not archive_unfinished:
            raise UnfinishedBaseline(f"{out} holds an unfinished baseline: resume it (rerun without --new-baseline) "
                                     "or pass --archive-unfinished to archive it and start over")
        if (new_baseline or archive_unfinished) and out.exists():
            dest = base / f"dev_baseline.archived-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
            os.rename(out, dest)  # never delete a baseline that may already have been labeled
            log.warning("archived the previous dev baseline to %s", dest)
        if (out / "DONE.json").exists():
            raise BaselineAlreadyDone(f"{out / 'DONE.json'} exists: pass --new-baseline to archive it and run again")
        proto = {**deps.protocol(), "topics": topics, "seeds": seeds, "systems": order, "dry_run": dry_run,
                 "judge_prompt_version": PROMPT_VERSION, "judge_prompt_sha256": prompt_sha256(),
                 "judge_mode": JUDGE_MODE, "k": K, **_contract(deps), "T": deps.cfg.T.isoformat(),
                 "scoring_date": deps.cfg.scoring_date.isoformat()}
        check_protocol(out / "protocol.json", proto, write=False)  # a refused resume spends nothing
        check_caps(deps.spend.budgets)
        ph = check_protocol(out / "protocol.json", proto)
        rep = BaselineReport(out=out)
        restore_spend(deps.spend, out)
        started = _now()
        try:
            deps.spend.new_round()  # one invocation is one round for the per-round cap, as in the experiment
            deps.spend.new_run()
            guards = deps.guards()  # the leak guards, last precondition before the first unit (as loop, experiment)
            pools = {t: _pool(deps, out, t) for t in topics}  # system-independent, before any system runs
            for t in topics:
                for k in seeds:
                    for s in order:
                        rep.units_run += _system_unit(deps, out, s, t, k)
            for s in order:
                for t in topics:
                    for k in seeds:
                        _score_unit(deps, out, s, t, k, pools[t])
            rep.done = {"protocol_hash": ph, "systems": order, "topics": topics, "seeds": seeds, "dry_run": dry_run,
                        "judge_prompt_version": PROMPT_VERSION, "judge_prompt_sha256": prompt_sha256(),
                        "judge_mode": JUDGE_MODE, "k": K, **_contract(deps),
                        "unfrozen_judge": UNFROZEN_JUDGE_EXCEPTION,
                        "guards": [g.model_dump(mode="json") for g in guards or []],
                        "pool_sizes": {t: len(p) for t, p in pools.items()},
                        "excluded_topics": [t for t in topics if len(pools[t]) < metrics.MIN_POOL],
                        "degraded_units": _degraded_units(out, order, topics, seeds),
                        "nondefault_source_units": _degraded_units(out, order, topics, seeds, "nondefault_sources"),
                        "counts": {"gap_units": len(order) * len(topics) * len(seeds), "pools": len(topics)},
                        "spend_total_usd": deps.spend.total, "started": started, "finished": _now()}
            write_once(out / "DONE.json", rep.done)
        except BudgetExceeded as e:
            rep.stop_reason, rep.stop_scope = "budget", budget_scope(e)
            log.warning("dev baseline stopped by the %s spend cap: %s", rep.stop_scope, e)
        finally:
            save_spend(deps.spend, out)
        return rep


def _degraded_units(out: Path, systems, topics, seeds, key: str = "degraded_retrieval") -> list[str]:
    """Gap units whose retrieval skipped a query after a source failure (D-T23), or (key nondefault_sources, D-T26)
    ran on a reduced source set: flagged, never treated as clean."""
    return [f"{s}/{t}/seed{k}" for s in systems for t in topics for k in seeds
            if (load_unit(out / "gaps" / s / t / f"seed{k}.json") or {}).get(key)]


def _pool(deps, out: Path, t: str) -> list[Paper]:
    f = out / "pools" / f"{t}.json"
    if (rec := load_unit(f)) is not None:
        return [Paper.model_validate(p) for p in rec["papers"]]
    deps.spend.new_run()
    pool, meta = future_pool.topic_pool(deps.future, deps.past, topic_area(t))  # the ONE shared pool path (D57)
    atomic_write_text(f, json.dumps({"topic": t, **meta, "size": len(pool), "excluded": len(pool) < metrics.MIN_POOL,
                                     "papers": [p.model_dump(mode="json") for p in pool], "created": _now()}))
    return pool


def _system_unit(deps, out: Path, s: str, t: str, k: int) -> int:
    f = out / "gaps" / s / t / f"seed{k}.json"
    if load_unit(f) is not None:
        return 0
    deps.spend.new_run()  # the same per-run cap for every unit
    started, cost0 = _now(), deps.spend.total
    o = deps.run_system(s, t, topic_area(t), k, None)  # state is used by C only, and C never runs here
    atomic_write_text(f, json.dumps({"system": s, "topic": t, "seed": k, **o.model_dump(mode="json"),
                                     "started": started, "ended": _now(), "cost_usd": deps.spend.total - cost0},
                                    indent=2))
    return 1


def _score_unit(deps, out: Path, s: str, t: str, k: int, pool: list[Paper]) -> None:
    f = out / "scores" / s / t / f"seed{k}.json"
    if load_unit(f) is not None:
        return
    gaps = [Gap.model_validate(g) for g in load_unit(out / "gaps" / s / t / f"seed{k}.json")["gaps"]]
    deps.spend.new_run()
    if len(pool) < metrics.MIN_POOL:  # excluded topic: no judge call, no candidates
        results = None
    else:
        results = metrics.judge_results(gaps, pool, deps.judge_llm, embedder=deps.embedder, mode=JUDGE_MODE,
                                        require_frozen=False)  # UNFROZEN_JUDGE_EXCEPTION
    atomic_write_text(f, json.dumps({
        "system": s, "topic": t, "seed": k, "n_gaps": len(gaps), "excluded": results is None,
        "scores": [r.scores for r in results] if results else [{} for _ in gaps],
        "ok": [r.ok for r in results] if results else [False for _ in gaps],
        "prompt_version": PROMPT_VERSION, "prompt_sha256": prompt_sha256(), **_contract(deps), "mode": JUDGE_MODE,
        "k": K, "created": _now()}, indent=2))


# ---------------- labeling-input export ----------------

def export_labeling_inputs(runs_dir: Path, out_path: Path) -> Path:
    """One JSON file for `labeling.cli make-pairs --inputs`: outputs (system -> topic -> gaps, seeds in order),
    pools (topic -> papers), judge_scores (system -> topic -> one {paper_id: score} per gap), plus prompt_sha256 and
    prompt_version of the judge that scored them. Reads <runs_dir>/dev_baseline only (never the dry dir). Refuses
    system C, any topic outside split.dev (test and dry included), a dry baseline and any shape mismatch."""
    out = Path(runs_dir) / "dev_baseline"
    if not (out / "DONE.json").exists():
        raise LabelingInputError(f"{out / 'DONE.json'} missing: finish run-baseline (live, not --dry-run) first")
    done = json.loads((out / "DONE.json").read_text())
    if done.get("dry_run") is not False:
        raise LabelingInputError("a dry-run baseline is never exported for labeling")
    systems, topics, seeds = done["systems"], done["topics"], done["seeds"]
    on_disk = {p.name for p in (out / "gaps").iterdir()} | {p.name for p in (out / "scores").iterdir()}
    if bad := sorted((set(systems) | on_disk) - set(SYSTEMS)):
        raise LabelingInputError(f"labeling pairs come from S, A and B only; refused systems: {bad}")
    dev = allowed_topic_set(False)
    disk_topics = {p.name for d in ("gaps", "scores") for s in (out / d).iterdir() for p in s.iterdir()}
    if bad := sorted((set(topics) | disk_topics) - dev):
        raise LabelingInputError(f"dev topics only; refused: {bad}")
    sha = done["judge_prompt_sha256"]
    if missing := [k for k in freeze.CONTRACT_FIELDS if done.get(k) is None]:
        raise LabelingInputError(f"{out / 'DONE.json'} records no {missing} (a baseline from before the judge "
                                 "contract was carried): rerun run-baseline --new-baseline")
    contract = {k: done[k] for k in freeze.CONTRACT_FIELDS}
    outputs, scores = {}, {}
    for s in systems:
        for t in topics:
            for k in seeds:
                g = load_unit(out / "gaps" / s / t / f"seed{k}.json")
                sc = load_unit(out / "scores" / s / t / f"seed{k}.json")
                if g is None or sc is None:
                    raise LabelingInputError(f"{s}/{t}/seed{k}: unit file missing")
                if sc["prompt_sha256"] != sha:
                    raise LabelingInputError(f"{s}/{t}/seed{k} was scored under another judge prompt")
                if any(sc.get(c) != v for c, v in contract.items()):
                    raise LabelingInputError(f"{s}/{t}/seed{k} was scored under another judge.py or judge model")
                gaps = [Gap.model_validate(x).model_dump(mode="json") for x in g["gaps"]]
                if len(gaps) != len(sc["scores"]) or not all(
                        isinstance(d, dict) and all(isinstance(v, int) for v in d.values()) for d in sc["scores"]):
                    raise LabelingInputError(f"{s}/{t}/seed{k}: {len(gaps)} gaps but {len(sc['scores'])} score maps")
                outputs.setdefault(s, {}).setdefault(t, []).extend(gaps)
                scores.setdefault(s, {}).setdefault(t, []).extend(sc["scores"])
    pools = {}
    for t in topics:
        if (rec := load_unit(out / "pools" / f"{t}.json")) is None:
            raise MissingInput(f"pool of {t} missing")
        pools[t] = [Paper.model_validate(p).model_dump(mode="json") for p in rec["papers"]]
    data = {"format": "navigator-labeling-inputs-v1", "prompt_sha256": sha, **contract,
            "prompt_version": done["judge_prompt_version"], "judge_mode": done["judge_mode"],
            "baseline_protocol_hash": done["protocol_hash"], "dev_topics": topics, "seeds": seeds,
            "outputs": outputs, "pools": pools, "judge_scores": scores, "created": _now()}
    atomic_write_text(Path(out_path), json.dumps(data, indent=2))
    return Path(out_path)
