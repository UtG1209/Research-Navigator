"""Loop CLI. Dry run (default): one round on the dry topics under runs/loop/dry/. Live: --run --confirm-live.
Both need a finite --cap-usd (total USD for this invocation; per-run and per-round caps are clipped to it).

  uv run python -m navigator.loop --dry-run --cap-usd 5
  uv run python -m navigator.loop --run --confirm-live --cap-usd 100 --rounds 5
  uv run python -m navigator.loop --finish --confirm-live   (freeze the best state so far; spends nothing)
A budget stop never freezes: the loop stays resumable (raise the cap and rerun, or --finish).
"""
import argparse
import logging
import math
import sys
from pathlib import Path

from navigator.loop.orchestrate import finish_loop
from navigator.systems.factory import ROOT

RUNS_DIR = ROOT / "runs" / "loop"


def stop_message(res) -> str:
    if res.stop_reason != "budget":
        return ""
    return (f"STOPPED by the {res.stop_scope} spend cap. Nothing was frozen and the loop is resumable: raise the "
            f"{res.stop_scope} cap (base.yaml budgets or --cap-usd) and rerun the same command, or run "
            "--finish --confirm-live to freeze the best state so far.")


def _start(runs_dir: Path, dry_run: bool, cap: float, rounds: int) -> int:
    from navigator.config.loader import Budgets, load_config
    from navigator.loop.deps import RealDeps
    from navigator.loop.gate import StdinApprover
    from navigator.loop.orchestrate import run_loop
    from navigator.loop.state import loop_dir
    from navigator.topics.loader import load_split
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    b = cfg.budgets
    cfg = cfg.model_copy(update={"budgets": Budgets(per_run_usd=min(b.per_run_usd, cap),
                                                    per_round_usd=min(b.per_round_usd, cap), total_usd=cap)})
    split = load_split()
    deps = RealDeps.build(cfg, loop_dir(runs_dir, dry_run), dry_run=dry_run,
                          topics=split.dry if dry_run else split.dev)
    res = run_loop(deps, rounds=rounds, dry_run=dry_run, approver=StdinApprover(), runs_dir=runs_dir)
    print(f"rounds run {res.rounds_run}, kept {res.kept}, frozen round {res.frozen['round'] if res.frozen else None}; "
          f"spent {deps.spend.total:.4f} USD in total (cap {cap})")
    if msg := stop_message(res):
        print(msg, file=sys.stderr)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.loop")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="one round on the dry topics (default)")
    mode.add_argument("--run", action="store_true", help="the real loop on the dev topics")
    mode.add_argument("--finish", action="store_true", help="freeze the best state so far (needs --confirm-live)")
    ap.add_argument("--confirm-live", action="store_true", help="required with --run")
    ap.add_argument("--cap-usd", type=float, help="total USD cap for this invocation (required, finite)")
    ap.add_argument("--rounds", type=int, default=None, help="1-5 (live only; a dry run is one round)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    a = ap.parse_args(argv)
    if a.finish:
        if not a.confirm_live:
            print("refusing to freeze without --confirm-live", file=sys.stderr)
            return 2
        rec = finish_loop(a.runs_dir)
        print(f"frozen round {rec['round']} written to {a.runs_dir / 'frozen_round.json'}")
        return 0
    if a.cap_usd is None or not math.isfinite(a.cap_usd) or a.cap_usd <= 0:
        print("refusing to start: pass --cap-usd with a finite positive USD amount", file=sys.stderr)
        return 2
    if a.run and not a.confirm_live:
        print("refusing to start a live loop without --confirm-live", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    return _start(a.runs_dir, not a.run, a.cap_usd, a.rounds or (5 if a.run else 1))


if __name__ == "__main__":
    sys.exit(main())
