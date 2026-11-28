"""Test-topic experiment CLI (Task 17a). It runs ONCE: a finished experiment (DONE.json) is refused. Needs
--confirm-live and a finite total cap; --per-run-cap and --per-round-cap override base.yaml's budgets for THIS
invocation only (no file is edited; budgets are operational, not protocol, D53), else they are clipped to the total.
One invocation counts as one round for the per-round cap.

  uv run python -m navigator.experiment_cli --confirm-live --total-cap 60

A budget stop never writes DONE.json: the experiment stays resumable; rerun with a raised cap. Prints counts and
spend only, never a score.

  uv run python -m navigator.experiment_cli --repair-attempts-log

truncates ONLY a torn (incomplete) last line of runs/experiment_attempts.jsonl after printing it, and refuses
(exit 2) if any earlier line is unparseable. It runs nothing else.
"""
import argparse
import logging
import math
import sys
from pathlib import Path

from navigator.experiment import TestEvalAlreadyRun, run_test_experiment
from navigator.llm import OLLAMA_ERRORS
from navigator.systems.arc_runner import SearchAborted
from navigator.systems.factory import ROOT

RUNS_DIR = ROOT / "runs" / "loop"  # the loop's runs dir: frozen_round.json and states/ live there
_FLAG = {"per_run": "--per-run-cap", "per_round": "--per-round-cap", "total": "--total-cap"}


def _make_deps(cfg, runs_dir: Path):
    from navigator.experiment_deps import RealExperimentDeps
    return RealExperimentDeps.build(cfg, runs_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.experiment_cli")
    ap.add_argument("--confirm-live", action="store_true", help="required: this spends real money, once")
    ap.add_argument("--total-cap", type=float, help="total USD cap (required, finite)")
    ap.add_argument("--per-run-cap", type=float, help="per run USD cap, this invocation only")
    ap.add_argument("--per-round-cap", type=float, help="per invocation USD cap, this invocation only")
    ap.add_argument("--break-lock", action="store_true", help="remove a STALE loop.lock (its pid is dead)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--repair-attempts-log", action="store_true",
                    help="truncate a torn last line of the attempts log (printed first) and exit; runs nothing")
    a = ap.parse_args(argv)
    a.runs_dir = a.runs_dir.resolve()  # Docker mounts never see a relative path (E-L9)
    if a.repair_attempts_log:
        from navigator import experiment
        try:
            line = experiment.repair_attempts_log()
        except ValueError as e:
            print(f"refusing: {e}", file=sys.stderr)
            return 2
        print("attempts log repaired" if line is not None else "attempts log has no torn last line: unchanged")
        return 0
    if not a.confirm_live:
        print("refusing to start the test experiment without --confirm-live", file=sys.stderr)
        return 2
    given = [x for x in (a.total_cap, a.per_run_cap, a.per_round_cap) if x is not None]
    if a.total_cap is None or any(not math.isfinite(x) or x <= 0 for x in given):
        print("refusing to start: pass --total-cap and any per-run / per-round cap as finite positive USD amounts",
              file=sys.stderr)
        return 2
    from navigator.config.loader import budgets_for, load_config
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    try:
        budgets = budgets_for(cfg.budgets, a.total_cap, a.per_run_cap, a.per_round_cap)
    except ValueError as e:
        print(f"refusing to start: caps must satisfy per_run <= per_round <= total ({e})", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = cfg.model_copy(update={"budgets": budgets})
    deps = _make_deps(cfg, a.runs_dir)
    try:
        res = run_test_experiment(deps, runs_dir=a.runs_dir, seeds=cfg.seeds, break_lock=a.break_lock)
    except TestEvalAlreadyRun as e:
        print(f"refusing: {e}; the test experiment runs once and is never rerun", file=sys.stderr)
        return 2
    except SearchAborted as e:  # a rate limit, not a leak: finished units are kept, DONE.json not written
        print(f"STOPPED: {e}; the experiment is resumable, rerun the same command later", file=sys.stderr)
        return 3
    except OLLAMA_ERRORS as e:  # the local model is down, missing, busy or the prompt does not fit (D89)
        print(f"refusing: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    if res.stop_reason == "budget":
        flag = _FLAG.get(res.stop_scope, "--per-run-cap / --per-round-cap / --total-cap")
        print(f"STOPPED by the {res.stop_scope} spend cap after {res.units_run} new units; spent "
              f"{deps.spend.total:.4f} USD in total. DONE.json was not written and the experiment is resumable: "
              f"raise the {res.stop_scope} cap for the next invocation with {flag} and rerun.", file=sys.stderr)
        return 3
    d = res.done
    print(f"test experiment finished: {d['counts']} units, excluded topics {d['excluded_topics']}, "
          f"spent {deps.spend.total:.4f} USD in total; results in {res.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
