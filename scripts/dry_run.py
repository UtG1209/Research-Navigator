"""One real phase-1 ARC run on a dry topic under a hard spend cap (plan Task 6, step 5).

Needs: GROQ_API_KEY in .env, Docker running, the image built (navigator.isolation.container.build_image).
Usage: uv run python scripts/dry_run.py --cap 2.0 [--system A] [--topic "..."]
Refuses to run without --cap. Prints the spend; record it in docs/cost-estimate.md by hand.
"""
import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_env(path: Path) -> None:
    for ln in path.read_text().splitlines() if path.exists() else []:
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def resolve_resume(arg: str) -> Path | None:
    """An existing directory directly inside runs/dry (symlinks and .. resolved), else None."""
    p = Path(arg).resolve()
    return p if p.is_dir() and p.parent == (ROOT / "runs" / "dry").resolve() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, help="hard USD cap for this run (required)")
    ap.add_argument("--system", default="A", choices=["A", "B", "C"])
    ap.add_argument("--topic", default="efficient fine-tuning of small language models")
    ap.add_argument("--resume", metavar="RUN_DIR", help="resume an existing run dir under runs/dry (cached searches are kept)")
    ap.add_argument("--sources", default=None, metavar="LIST",
                    help="proxy search sources, e.g. arxiv or openalex,arxiv (dry runs only; default both; the result is "
                         "marked nondefault_sources when reduced; D-T26)")
    ap.add_argument("--build", action="store_true", help="build the container image first")
    a = ap.parse_args()
    if a.cap is None or a.cap <= 0:
        print("refusing to run: pass --cap USD (a positive spend cap)", file=sys.stderr)
        return 2
    resume = None
    if a.resume:
        resume = resolve_resume(a.resume)
        if resume is None:
            print("refusing to run: --resume must be an existing directory under runs/dry", file=sys.stderr)
            return 2
    sources = None
    if a.sources is not None:
        from navigator.search.sources import parse_sources
        try:
            sources = parse_sources(a.sources)
        except ValueError as e:
            print(f"refusing to run: {e}", file=sys.stderr)
            return 2
    load_env(ROOT / ".env")
    from navigator.config.loader import Budgets, load_config
    from navigator.isolation.container import build_image
    from navigator.llm import OLLAMA_ERRORS, BudgetExceeded
    from navigator.loop.trace import context_summary
    from navigator.systems.arc_runner import SearchAborted, SourcesMismatch, run_phase1
    from navigator.systems.factory import get_agent

    cfg = load_config(ROOT / "navigator/config/base.yaml")
    if cfg.agent.provider == "groq" and not os.environ.get("GROQ_API_KEY"):
        print("refusing to run: GROQ_API_KEY missing (put it in .env)", file=sys.stderr)
        return 2
    cfg = cfg.model_copy(update={"budgets": Budgets(per_run_usd=a.cap, per_round_usd=a.cap, total_usd=a.cap)})
    agent = get_agent(cfg)
    if a.build:
        build_image()
    from navigator.isolation.snapshot import DEV_SEED
    empty = a.system != "A" and not list(DEV_SEED.glob("*.jsonl"))
    if empty:
        print(f"WARNING: {DEV_SEED} has no lessons; this {a.system} dry run behaves like A. Not a real {a.system} run.",
              file=sys.stderr)
    run_dir = resume or ROOT / "runs" / "dry" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    try:
        r = run_phase1(a.system, a.topic, 0, run_dir, cfg=cfg, agent=agent, allow_empty_lessons=True,
                       search_sources=sources)
        if r.nondefault_sources:
            print(f"WARNING: NON-DEFAULT search sources {r.search_sources}: a plumbing check, not a clean run", file=sys.stderr)
        print(f"gaps: {len(r.gaps)} (dropped {r.n_dropped}, status {r.status}), retrieved: {len(r.retrieved)}")
    except BudgetExceeded as e:
        print(f"stopped by budget: {e}")
    except SourcesMismatch as e:
        print(f"refusing: {e}", file=sys.stderr)
        return 2
    except SearchAborted as e:  # a rate limit, not a leak: resume later with --resume
        print(f"stopped: {e}; resume later with --resume {run_dir}", file=sys.stderr)
        return 3
    except OLLAMA_ERRORS as e:
        print(f"refusing: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    finally:
        print(f"spent: {agent.tracker.total:.4f} USD of cap {a.cap}; run dir: {run_dir}")
        if summary := context_summary(run_dir):  # size ollama.num_ctx from this (runbook 1a, D89)
            print("largest prompts per stage:\n" + summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
