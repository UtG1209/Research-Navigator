"""Noise-floor driver (Task 20, spec section 7 rev 2, hard rule 7, decisions.md D64, D67). Run once before the loop:

  uv run python -m navigator.noise_cli --dry-run --total-cap 5
  uv run python -m navigator.noise_cli --live --confirm-live --total-cap 40 --per-run-cap 2 --per-round-cap 40

It evaluates the UNCHANGED agent (the accepted state at loop start: runs/loop/states/round-0 if the loop already
snapshotted it, else the real tree's C.yaml with no override files) on the DEV topics with the frozen judge, through
the loop's own RealDeps.evaluate (agent calls bypass the LLM cache, use_cache=False), and writes
runs/loop/noise.json, the file the loop's gate loads (load_gate_noise). Estimators (noise.py):
  --estimator single-seed (default): 5 full dev evaluations with ONE seed each (seeds 2000-2004), noise = sd / sqrt(k)
  --estimator repeats: --repeats n >= 3 full gate-protocol evaluations (k seeds each), noise = sd of their dev means
A dry run uses the dry topics and writes runs/loop/dry/noise.json, whose topics never match the gate's protocol.
Preconditions fail closed before any spend, in this order: loop lock, noise file protocol (identical: resume and
spend nothing; different: refused unless --overwrite), spend caps, split and topic locks, frozen judge, non-empty
lessons store (live), unchanged agent, then the leak guards (they spend) last. A budget stop exits 3 and is
resumable (finished evaluations are cached). A zero noise on any metric is refused (exit 2) and written only with
--allow-zero; the gate still refuses such a file, so a written or resumed zero file exits 3. The file records the
measured agent state (deps.agent_state_meta: initial C.yaml, start state, lessons MANIFEST.json sha256s); the loop
refuses noise from another state. Exit 2: refused.
"""
import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from navigator.isolation import snapshot as _snapshot
from navigator.isolation.snapshot import has_frozen_store
from navigator.llm import OLLAMA_ERRORS, BudgetExceeded
from navigator.loop.deps import EvalResult, agent_state_meta, noise_meta
from navigator.loop.noise import (DEFAULT_SINGLE_SEEDS, MIN_REPEATS, REPEATS_SD, SINGLE_SEED, NoiseProtocolMismatch,
                                  NoiseResult, load_noise, measure, measure_from_single_seed_runs, stored_protocol)
from navigator.loop.state import (StateMismatch, _override_files, budget_scope, check_caps, load_eval,
                                  loop_dir, loop_lock, protocol_hash, restore_spend, save_eval, save_spend,
                                  start_state, state_hash)
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.systems.factory import ROOT
from navigator.topics.loader import TopicNotAllowed, assert_split_frozen, assert_topics_frozen, load_split

RUNS_DIR = ROOT / "runs" / "loop"  # the loop's runs dir: same lock, and the noise file RealDeps.build reads
BASE_YAML = ROOT / "navigator/config/base.yaml"
ESTIMATORS = {"single-seed": SINGLE_SEED, "repeats": REPEATS_SD}
REPEAT_SEED0 = 3000  # repeat i evaluates seeds 3000 + i*k .. 3000 + i*k + k - 1: disjoint from the loop and 2000-2004
_FLAG = {"per_run": "--per-run-cap", "per_round": "--per-round-cap", "total": "--total-cap"}
log = logging.getLogger(__name__)


@dataclass
class NoiseRun:
    path: Path
    result: NoiseResult | None
    written: bool = False
    stop_reason: str | None = None
    stop_scope: str | None = None
    zero_metrics: list[str] = field(default_factory=list)
    resumed: bool = False


def _make_deps(cfg, runs_dir: Path, dry_run: bool):
    from navigator.loop.deps import RealDeps
    split = load_split()
    return RealDeps.build(cfg, loop_dir(runs_dir, dry_run), dry_run=dry_run, topics=split.dry if dry_run else split.dev)


def driver_meta(cfg, topics: list[str], agent_state: dict) -> dict:
    from navigator.scoring.judge import PROMPT_PATH
    return noise_meta(cfg, topics, BASE_YAML, PROMPT_PATH, agent_state)


def _unchanged_state(runs_dir: Path, repo_root: Path) -> tuple[Path, Path]:
    ov, cp = start_state(runs_dir, repo_root)
    if not (Path(runs_dir) / "states" / "round-0" / "state.json").exists() and _override_files(ov):
        raise StateMismatch(f"{ov} has override files and no round-0 snapshot exists: not the unchanged agent")
    return ov, cp


def run_noise(deps, *, runs_dir: Path = RUNS_DIR, dry_run: bool = True, estimator: str = "single-seed",
              repeats: int = MIN_REPEATS, overwrite: bool = False, allow_zero: bool = False, break_lock: bool = False,
              repo_root: Path = ROOT, topics: list[str] | None = None) -> NoiseRun:
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {list(ESTIMATORS)}")
    if type(repeats) is not int or repeats < MIN_REPEATS:
        raise ValueError(f"--repeats must be an int >= {MIN_REPEATS}")
    split = load_split()
    pool = split.dry if dry_run else split.dev
    topics = list(pool) if topics is None else list(topics)
    if not topics or not set(topics) <= set(pool) or (not dry_run and set(topics) != set(pool)):
        raise TopicNotAllowed(f"noise topics must be {'dry topics' if dry_run else 'the full dev list'}: {topics}")
    out = loop_dir(runs_dir, dry_run)
    with loop_lock(out, break_lock):
        return _run(deps, out, Path(runs_dir), dry_run, ESTIMATORS[estimator], repeats, overwrite, allow_zero,
                    Path(repo_root), topics)


def _run(deps, out, runs_dir, dry_run, est, repeats, overwrite, allow_zero, repo_root, topics) -> NoiseRun:
    path, meta = out / "noise.json", driver_meta(deps.cfg, topics, agent_state_meta(runs_dir, repo_root))
    proto = stored_protocol(meta, est)
    k = deps.cfg.seeds
    seeds = list(DEFAULT_SINGLE_SEEDS) if est == SINGLE_SEED else [REPEAT_SEED0 + i * k for i in range(repeats)]
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("protocol") == proto and old.get("seeds") == seeds:
            res = load_noise(path, meta)
            zero = [m for m, v in res.se_by_metric.items() if not v > 0]  # an --allow-zero file stays invalid (A2)
            return NoiseRun(path, res, written=True, resumed=True, zero_metrics=zero)
        if not overwrite:
            raise NoiseProtocolMismatch(f"{path} exists for a different protocol: pass --overwrite to replace it")
    check_caps(deps.spend.budgets)
    assert_split_frozen()
    assert_topics_frozen()
    deps.judge_frozen()
    if not dry_run and not has_frozen_store():
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} holds no frozen store (lessons.jsonl and MANIFEST.json); C "
                                "would not start from it")
    ov, cp = _unchanged_state(runs_dir, repo_root)
    sha, ph = state_hash(ov, cp), protocol_hash(proto)
    work = out / "evals" / f"noise-{ph}"
    restore_spend(deps.spend, work)

    def evaluate(seeds: list[int]) -> dict:
        tag = f"noise-{ph}/{sha}/seeds-{seeds[0]}-{seeds[-1]}"
        cached = load_eval(out, tag)
        if cached is not None:
            return EvalResult.model_validate(cached).means()
        deps.spend.new_run()
        try:
            ev = deps.evaluate(ov, cp, topics, seeds, tag)  # the loop's evaluation, never a copy of it
        finally:
            save_spend(deps.spend, work)
        if state_hash(ov, cp) != sha:
            raise StateMismatch("the unchanged agent's files changed during the noise evaluation")
        save_eval(out, tag, ev.model_dump(mode="json"))
        return ev.means()

    cand = out / "noise.candidate.json"
    try:
        deps.spend.new_round()  # one invocation is one round for the per-round cap
        deps.spend.new_run()
        deps.guards()  # the only spending precondition, last
        if est == SINGLE_SEED:
            res = measure_from_single_seed_runs(lambda s: evaluate([s]), seeds, k, out_path=cand, meta=meta,
                                                overwrite=True)
        else:
            res = measure(lambda b: evaluate(list(range(b, b + k))), repeats, seeds=seeds, out_path=cand, meta=meta,
                          overwrite=True, seeds_per_evaluation=k)
    except BudgetExceeded as e:  # resumable: every finished evaluation is cached under work/
        scope = budget_scope(e)
        log.warning("noise driver stopped by the %s spend cap: %s", scope, e)
        return NoiseRun(path, None, stop_reason="budget", stop_scope=scope)
    finally:
        save_spend(deps.spend, work)
    zero = [m for m, v in res.se_by_metric.items() if not v > 0]
    if zero and not allow_zero:
        cand.unlink(missing_ok=True)
        return NoiseRun(path, res, zero_metrics=zero)
    os.replace(cand, path)
    return NoiseRun(path, res, written=True, zero_metrics=zero)


def estimate_line(cfg, n_topics: int, estimator: str, repeats: int) -> str:
    from navigator.devbaseline.cli import estimate
    n = n_topics * (len(DEFAULT_SINGLE_SEEDS) if estimator == "single-seed" else repeats * cfg.seeds)
    return estimate(cfg, n, 0, n)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.noise_cli")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="the dry topics under <runs-dir>/dry (default)")
    mode.add_argument("--live", action="store_true", help="the dev topics (needs --confirm-live and all three caps)")
    ap.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--total-cap", type=float, help="total USD cap (required, finite)")
    ap.add_argument("--per-run-cap", type=float, help="per ARC run USD cap (required live)")
    ap.add_argument("--per-round-cap", type=float, help="USD cap for this invocation (required live)")
    ap.add_argument("--estimator", choices=list(ESTIMATORS), default="single-seed")
    ap.add_argument("--repeats", type=int, default=MIN_REPEATS, help="full evaluations for --estimator repeats (>= 3)")
    ap.add_argument("--overwrite", action="store_true", help="replace a noise file of another protocol")
    ap.add_argument("--allow-zero", action="store_true", help="write a zero noise anyway (the gate still refuses it)")
    ap.add_argument("--break-lock", action="store_true", help="remove a STALE loop.lock (its pid is dead)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    a = ap.parse_args(argv)
    a.runs_dir = a.runs_dir.resolve()  # Docker mounts never see a relative path (E-L9)
    if a.live and not a.confirm_live:
        print("refusing to start a live noise run without --confirm-live", file=sys.stderr)
        return 2
    caps = (a.total_cap, a.per_run_cap, a.per_round_cap)
    needed = caps if a.live else caps[:1]
    given = [x for x in caps if x is not None]
    if any(x is None for x in needed) or any(not math.isfinite(x) or x <= 0 for x in given):
        print("refusing to start: pass --total-cap (and, live, --per-run-cap and --per-round-cap) as finite positive "
              "USD amounts", file=sys.stderr)
        return 2
    if a.estimator == "repeats" and a.repeats < MIN_REPEATS:
        print(f"refusing: --repeats must be >= {MIN_REPEATS}", file=sys.stderr)
        return 2
    from navigator.config.loader import budgets_for, load_config
    cfg = load_config(BASE_YAML)
    try:
        cfg = cfg.model_copy(update={"budgets": budgets_for(cfg.budgets, *caps)})
    except ValueError as e:
        print(f"refusing to start: caps must satisfy per_run <= per_round <= total ({e})", file=sys.stderr)
        return 2
    split = load_split()
    print(estimate_line(cfg, len(split.dev if a.live else split.dry), a.estimator, a.repeats))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    deps = _make_deps(cfg, a.runs_dir, not a.live)
    try:
        res = run_noise(deps, runs_dir=a.runs_dir, dry_run=not a.live, estimator=a.estimator, repeats=a.repeats,
                        overwrite=a.overwrite, allow_zero=a.allow_zero, break_lock=a.break_lock)
    except OLLAMA_ERRORS as e:  # the local model is down, missing, busy or the prompt does not fit (D89)
        print(f"refusing: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if res.stop_reason == "budget":
        flag = _FLAG.get(res.stop_scope, "--per-run-cap / --per-round-cap / --total-cap")
        print(f"STOPPED by the {res.stop_scope} spend cap; spent {deps.spend.total:.4f} USD in total. Nothing was "
              f"written and finished evaluations are cached: raise the cap with {flag} and rerun.", file=sys.stderr)
        return 3
    if res.zero_metrics:
        print(f"INVALID noise: zero for {res.zero_metrics}. The metric was identical in every repeat, so its noise "
              "cannot be estimated from these repeats (more seeds or repeats are needed, or the LLM cache was not "
              "bypassed). The gate refuses a zero noise.", file=sys.stderr)
        if not res.written:
            print("Not written; rerun with --allow-zero to keep the record (the gate will still refuse it).",
                  file=sys.stderr)
            return 2
        print(f"{res.path} {'exists' if res.resumed else 'was written'} with a zero noise: the gate REFUSES this "
              "file. Measure again with --overwrite and more seeds or repeats.", file=sys.stderr)
        return 3
    noise = res.result
    print(f"noise floor {'resumed from' if res.resumed else 'written to'} {res.path} ({noise.estimator}, n={noise.n}); "
          f"gate noise per metric {noise.se_by_metric}; spent {deps.spend.total:.4f} USD in total")
    return 0


if __name__ == "__main__":
    sys.exit(main())
