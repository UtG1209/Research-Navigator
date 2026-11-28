"""Loop CLI. Dry run (default): one round on the dry topics under runs/loop/dry/. Live: --run --confirm-live.
Both need a finite total cap: --total-cap (or its older name --cap-usd). --per-run-cap and --per-round-cap override
the base.yaml budgets for THIS invocation only (no file is edited; budgets are operational, not protocol, D53);
without them both are clipped to the total. Ordering per_run <= per_round <= total is enforced.

  uv run python -m navigator.loop --dry-run --cap-usd 5
  uv run python -m navigator.loop --run --confirm-live --cap-usd 100 --rounds 5
  uv run python -m navigator.loop --finish --confirm-live   (freeze the best state so far; spends nothing)
A budget stop never freezes: the loop stays resumable (rerun with a raised cap override, or --finish).
"""
import argparse
import logging
import math
import sys
from pathlib import Path

from navigator.config.loader import budgets_for  # noqa: F401  (re-exported; tests and callers use cli.budgets_for)
from navigator.loop.orchestrate import finish_loop
from navigator.systems.factory import ROOT

RUNS_DIR = ROOT / "runs" / "loop"
REPO_ROOT = ROOT
_FLAG = {"per_run": "--per-run-cap", "per_round": "--per-round-cap", "total": "--total-cap"}


def _make_deps(cfg, loop_dir: Path, dry_run: bool, topics: list[str]):
    from navigator.loop.deps import RealDeps
    return RealDeps.build(cfg, loop_dir, dry_run=dry_run, topics=topics)


def _approver():
    from navigator.loop.gate import StdinApprover
    return StdinApprover()


def stop_message(res) -> str:
    if res.stop_reason == "search_aborted":
        return "STOPPED: search was rate limited (E-L4), not a leak. The loop is resumable: rerun the same command later."
    if res.stop_reason != "budget":
        return ""
    flag = _FLAG.get(res.stop_scope, "--per-run-cap / --per-round-cap / --total-cap")
    return (f"STOPPED by the {res.stop_scope} spend cap. Nothing was frozen and the loop is resumable: raise the "
            f"{res.stop_scope} cap for the next invocation with {flag} (no file needs editing) and rerun, or run "
            "--finish --confirm-live to freeze the best state so far.")


def _start(runs_dir: Path, dry_run: bool, cap: float, rounds: int, *, budgets=None, break_lock: bool = False) -> int:
    from navigator.config.loader import load_config
    from navigator.loop.orchestrate import run_loop
    from navigator.loop.state import loop_dir
    from navigator.topics.loader import load_split
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    cfg = cfg.model_copy(update={"budgets": budgets or budgets_for(cfg.budgets, cap)})
    split = load_split()
    deps = _make_deps(cfg, loop_dir(runs_dir, dry_run), dry_run, split.dry if dry_run else split.dev)
    res = run_loop(deps, rounds=rounds, dry_run=dry_run, approver=_approver(), runs_dir=runs_dir,
                   repo_root=REPO_ROOT, break_lock=break_lock)
    print(f"rounds run {res.rounds_run}, kept {res.kept}, frozen round {res.frozen['round'] if res.frozen else None}; "
          f"spent {deps.spend.total:.4f} USD in total (cap {cap})")
    if msg := stop_message(res):
        print(msg, file=sys.stderr)
        return 3
    if dry_run:
        from navigator.loop.trace import context_summary
        if summary := context_summary(loop_dir(runs_dir, dry_run)):  # size ollama.num_ctx (runbook 1a, D89)
            print("largest prompts per stage:\n" + summary)
        return _replay_go_no_go(res.replay_check)
    return 0


REPLAY_MESSAGES = {
    "unavailable": "the regression replay of a single ARC stage from a snapshot FAILED in the dry round: the live "
                   "loop would drop every gated round after round 1 (\"regression replay unavailable\"), so C would "
                   "stay at its start state. Do not start the live loop; fix stage replay first.",
    "not_exercised": "the dry round reached no regression replay (no case was replayed), so whether ARC can replay "
                     "one stage from a snapshot is unverified: the live loop would drop every gated round after round "
                     "1 if it cannot. Do not start the live loop until a dry run reports replay_check: ok."}


def _replay_go_no_go(check: str | None) -> int:
    """Exit 4 unless the dry round proved stage replay works (final review I5)."""
    print(f"replay_check: {check}")
    if check == "ok":
        return 0
    print(f"NO-GO: {REPLAY_MESSAGES.get(check, REPLAY_MESSAGES['not_exercised'])}", file=sys.stderr)
    return 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.loop")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="one round on the dry topics (default)")
    mode.add_argument("--run", action="store_true", help="the real loop on the dev topics")
    mode.add_argument("--finish", action="store_true", help="freeze the best state so far (needs --confirm-live)")
    ap.add_argument("--confirm-live", action="store_true", help="required with --run")
    ap.add_argument("--cap-usd", type=float, help="total USD cap for this invocation (same as --total-cap)")
    ap.add_argument("--total-cap", type=float, help="total USD cap (required unless --cap-usd is given, finite)")
    ap.add_argument("--per-run-cap", type=float, help="per ARC run USD cap, this invocation only")
    ap.add_argument("--per-round-cap", type=float, help="per round USD cap, this invocation only")
    ap.add_argument("--break-lock", action="store_true", help="remove a STALE loop.lock (its pid is dead)")
    ap.add_argument("--rounds", type=int, default=None, help="1-5 (live only; a dry run is one round)")
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    a = ap.parse_args(argv)
    a.runs_dir = a.runs_dir.resolve()  # Docker mounts never see a relative path (E-L9)
    if a.finish:
        if not a.confirm_live:
            print("refusing to freeze without --confirm-live", file=sys.stderr)
            return 2
        rec = finish_loop(a.runs_dir, break_lock=a.break_lock)
        print(f"frozen round {rec['round']} written to {a.runs_dir / 'frozen_round.json'}")
        return 0
    total = a.total_cap if a.total_cap is not None else a.cap_usd
    given = [x for x in (total, a.per_run_cap, a.per_round_cap) if x is not None]
    if total is None or any(not math.isfinite(x) or x <= 0 for x in given):
        print("refusing to start: pass --total-cap (or --cap-usd) and any per-run / per-round cap as finite positive "
              "USD amounts", file=sys.stderr)
        return 2
    if a.run and not a.confirm_live:
        print("refusing to start a live loop without --confirm-live", file=sys.stderr)
        return 2
    from navigator.config.loader import load_config
    try:
        budgets = budgets_for(load_config(ROOT / "navigator/config/base.yaml").budgets, total, a.per_run_cap,
                              a.per_round_cap)
    except ValueError as e:
        print(f"refusing to start: caps must satisfy per_run <= per_round <= total ({e})", file=sys.stderr)
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    from navigator.llm import OLLAMA_ERRORS
    try:
        return _start(a.runs_dir, not a.run, total, a.rounds or (5 if a.run else 1), budgets=budgets,
                      break_lock=a.break_lock)
    except OLLAMA_ERRORS as e:  # the local model is down, missing, busy or the prompt does not fit (D89)
        print(f"refusing: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
