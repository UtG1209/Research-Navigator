"""Dev baseline CLI (Task 19, decisions.md D61-D63). Run by the user before hand labeling, in this order:

  uv run python -m navigator.devbaseline build-lessons --live --confirm-live --total-cap 10
  uv run python -m navigator.devbaseline run-baseline --live --confirm-live --total-cap 40
  uv run python -m navigator.devbaseline export-labeling-inputs --out labeling/inputs.json
  uv run python -m navigator.devbaseline finalize-manifest   # only after a build-lessons crash (MANIFEST.pending.json)

build-lessons and run-baseline default to a dry run (the dry topics, everything under <runs-dir>/dry/). A dry run
still calls the LLMs, so both modes need a finite --total-cap; --live also needs --confirm-live. --per-run-cap and
--per-round-cap override base.yaml's budgets for this invocation only (D53). A cost and token estimate (from
docs/cost-estimate.md's per-run assumptions) is printed before anything runs. A budget stop exits 3 and leaves
everything resumable: rerun with a raised cap. Exit 2: refused.
"""
import argparse
import json
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

from navigator.devbaseline.baseline import (SYSTEMS, BaselineAlreadyDone, LabelingInputError, UnfinishedBaseline,
                                            export_labeling_inputs, run_dev_baseline)
from navigator.devbaseline.lessons import (LessonProvenanceError, LessonsStoreExists, NoLessonsHarvested,
                                           build_dev_seed, finalize_manifest)
from navigator.isolation.snapshot import LessonsStoreCorrupt
from navigator.experiment_deps import MissingInput, RealExperimentDeps
from navigator.guards.models import LeakDetected
from navigator.llm import OLLAMA_ERRORS
from navigator.loop.trace import context_summary
from navigator.labeling.make_pairs import PromptMismatch, StaleLabelingInputs
from navigator.loop.state import LoopLocked, ProtocolChanged, ProtocolFileCorrupt, SpendCapMissing, loop_dir
from navigator.systems.arc_runner import EmptyLessonsStore, ShimPortInUse
from navigator.systems.factory import ROOT, reject_dropped
from navigator.topics.loader import TopicNotAllowed

class PreflightError(RuntimeError):
    pass


RUNS_DIR = ROOT / "runs" / "loop"  # the loop's runs dir: the same lock as the loop and the experiment
# every project refusal these commands can raise: a message on stderr and exit 2, never a traceback (review M-9)
REFUSALS = (PreflightError, EmptyLessonsStore, TopicNotAllowed, ProtocolChanged, ProtocolFileCorrupt, LoopLocked, LessonProvenanceError,
            MissingInput, PromptMismatch, UnfinishedBaseline, NoLessonsHarvested, LessonsStoreExists,
            BaselineAlreadyDone, LabelingInputError, StaleLabelingInputs, SpendCapMissing, LeakDetected, ShimPortInUse,
            LessonsStoreCorrupt, *OLLAMA_ERRORS)
_FLAG = {"per_run": "--per-run-cap", "per_round": "--per-round-cap", "total": "--total-cap"}
# docs/cost-estimate.md, per-run assumptions (input, output tokens): ARC stages 1-8, S, judge per scored run
ARC_TOKENS, S_TOKENS, JUDGE_TOKENS = (250_000, 80_000), (30_000, 6_000), (80_000, 20_000)


class RealDevDeps(RealExperimentDeps):
    """The experiment's real wiring (same agent, judge on the same tracker, PastSearch, FuturePool), with its run
    dirs under <loop dir>/dev_baseline and the A_harvest runner for build-lessons."""

    @classmethod
    def build(cls, cfg, runs_dir: Path, dry_run: bool = False) -> "RealDevDeps":
        d = super().build(cfg, runs_dir)
        d.dry_run, d.out = dry_run, loop_dir(Path(runs_dir), dry_run) / "dev_baseline"
        return d

    def phase1_kwargs(self, system, state):
        return {**super().phase1_kwargs(system, state), "allow_empty_lessons": self.dry_run}  # dry: no store yet

    def run_a_harvest(self, topic_id, area, seed, run_dir, harvest_dir) -> None:
        self._run_phase1("A", area, seed, run_dir, cfg=self.cfg, agent=self.agent, harvest_lessons_into=harvest_dir)

    def arc_commit(self) -> str:
        r = subprocess.run(["git", "-C", str(ROOT / "vendor/AutoResearchClaw"), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        return r.stdout.strip() or "unknown"


_KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "groq": "GROQ_API_KEY"}  # presence is checked, the value never read


def _make_embedder():
    from navigator.scoring.matcher import SpecterEmbedder
    return SpecterEmbedder()


def _preflight(cfg, env=None, make_embedder=None) -> None:
    """Fail fast (exit 2) on what would only break hours later, in the scoring phase: the judge's API key and the
    SPECTER model. Injectable (env, make_embedder) so fake-deps tests stay fast."""
    env = os.environ if env is None else env
    var = _KEY_ENV.get(cfg.judge.provider)
    if var and not env.get(var):
        raise PreflightError(f"the judge provider {cfg.judge.provider} needs {var} in the environment (not set)")
    try:
        (make_embedder or _make_embedder)().embed(["preflight"])
    except Exception as e:  # noqa: BLE001 - any load failure (offline, missing package, bad cache) is a refusal
        raise PreflightError(f"the SPECTER embedder cannot be loaded ({type(e).__name__}); fetch it into the "
                             "Hugging Face cache first") from None


def _make_deps(cfg, runs_dir: Path, dry_run: bool):
    return RealDevDeps.build(cfg, runs_dir, dry_run=dry_run)


def estimate(cfg, n_arc: int, n_s: int, n_judged: int) -> str:
    a_in = n_arc * ARC_TOKENS[0] + n_s * S_TOKENS[0]
    a_out = n_arc * ARC_TOKENS[1] + n_s * S_TOKENS[1]
    j_in, j_out = n_judged * JUDGE_TOKENS[0], n_judged * JUDGE_TOKENS[1]
    usd_a = (a_in * cfg.agent.input_usd_per_mtok + a_out * cfg.agent.output_usd_per_mtok) / 1e6
    usd_j = (j_in * cfg.judge.input_usd_per_mtok + j_out * cfg.judge.output_usd_per_mtok) / 1e6
    days = f"; at {cfg.agent.tpd} agent tokens per day that is {(a_in + a_out) / cfg.agent.tpd:.0f} days" \
        if cfg.agent.tpd else ""
    return (f"cost estimate (docs/cost-estimate.md assumptions, no retries): {n_arc} ARC runs, {n_s} S runs, "
            f"{n_judged} judged runs; agent {a_in / 1e6:.1f}M in / {a_out / 1e6:.1f}M out tokens = {usd_a:.2f} USD, "
            f"judge {j_in / 1e6:.1f}M in / {j_out / 1e6:.1f}M out tokens = {usd_j:.2f} USD, "
            f"total about {usd_a + usd_j:.2f} USD{days}")


def _budgets(a):
    from navigator.config.loader import budgets_for, load_config
    if a.live and not a.confirm_live:
        print("refusing to start a live run without --confirm-live", file=sys.stderr)
        return None
    given = [x for x in (a.total_cap, a.per_run_cap, a.per_round_cap) if x is not None]
    if a.total_cap is None or any(not math.isfinite(x) or x <= 0 for x in given):
        print("refusing to start: pass --total-cap and any per-run / per-round cap as finite positive USD amounts",
              file=sys.stderr)
        return None
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    try:
        return cfg.model_copy(update={"budgets": budgets_for(cfg.budgets, a.total_cap, a.per_run_cap,
                                                             a.per_round_cap)})
    except ValueError as e:
        print(f"refusing to start: caps must satisfy per_run <= per_round <= total ({e})", file=sys.stderr)
        return None


STOPPED = "STOPPED: search rate limited (E-L4), not a leak; finished units are kept, rerun the same command later"


def _stopped(rep, deps) -> int:
    flag = _FLAG.get(rep.stop_scope, "--per-run-cap / --per-round-cap / --total-cap")
    print(f"STOPPED by the {rep.stop_scope} spend cap after {rep.units_run} new units; spent {deps.spend.total:.4f} "
          f"USD in total. Everything is resumable: raise the cap with {flag} and rerun.", file=sys.stderr)
    return 3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m navigator.devbaseline")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build-lessons", "run-baseline"):
        p = sub.add_parser(name)
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--dry-run", action="store_true", help="the dry topics under <runs-dir>/dry (default)")
        mode.add_argument("--live", action="store_true", help="the dev topics (needs --confirm-live)")
        p.add_argument("--confirm-live", action="store_true")
        p.add_argument("--total-cap", type=float, help="total USD cap (required, finite)")
        p.add_argument("--per-run-cap", type=float)
        p.add_argument("--per-round-cap", type=float)
        p.add_argument("--break-lock", action="store_true", help="remove a STALE loop.lock (its pid is dead)")
        p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
        if name == "build-lessons":
            p.add_argument("--seeds", type=int, default=1, help="seeds per dev topic (default 1)")
        else:
            p.add_argument("--systems", help="DRY ONLY: comma list of A,S to run (default both; A is required)")
            p.add_argument("--max-topics", type=int, help="DRY ONLY: run only the first N dry topics (default all)")
            p.add_argument("--seeds", help="DRY ONLY: a count N (seeds 0..N-1; 1 = seed 0) or a comma list of seeds "
                           "(default: base.yaml seeds)")
            p.add_argument("--new-baseline", action="store_true", help="archive a FINISHED baseline and rerun")
            p.add_argument("--archive-unfinished", action="store_true",
                           help="archive an unfinished baseline (instead of resuming it) and start over")
    fm = sub.add_parser("finalize-manifest", help="recover a build that crashed before MANIFEST.json was final")
    fm.add_argument("--out-dir", type=Path, default=None, help="the store dir (default navigator/lessons/dev_seed)")
    e = sub.add_parser("export-labeling-inputs")
    e.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    e.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if hasattr(a, "runs_dir"):
        a.runs_dir = a.runs_dir.resolve()  # Docker mounts never see a relative path (E-L9)
    try:
        return _run(a)
    except REFUSALS as err:
        print(f"refusing: {type(err).__name__}: {err}", file=sys.stderr)
        return 2


def _run(a) -> int:
    if a.cmd == "finalize-manifest":
        print(f"finalized {finalize_manifest(a.out_dir)} (store sha256 matches the pending record)")
        return 0
    if a.cmd == "export-labeling-inputs":
        p = export_labeling_inputs(a.runs_dir, a.out)
        print(f"wrote {p}; next: python -m navigator.labeling.cli make-pairs --inputs {p} --out-dir labeling")
        return 0
    systems = seeds = None
    if a.cmd == "run-baseline" and (a.systems, a.max_topics, a.seeds) != (None, None, None):
        if a.live:
            print("refusing: --systems, --max-topics and --seeds are for the dry run only (the live protocol is "
                  "fixed)", file=sys.stderr)
            return 2
        if a.seeds is not None:
            try:
                raw = [int(x) for x in a.seeds.split(",")]
                seeds = raw if "," in a.seeds else list(range(raw[0]))
            except ValueError:
                seeds = []
            if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
                print(f"refusing: --seeds must be a count >= 1 or distinct non-negative ints, got {a.seeds!r}",
                      file=sys.stderr)
                return 2
        if a.systems is not None:
            systems = tuple(x.strip() for x in a.systems.split(","))
            if "B" in systems:
                try:
                    reject_dropped("B")
                except ValueError as e:
                    print(f"refusing: {e}", file=sys.stderr)
                    return 2
            if not systems or len(set(systems)) != len(systems) or not set(systems) <= set(SYSTEMS) or "A" not in systems:
                print(f"refusing: --systems must be distinct members of {SYSTEMS} (never C) and include A, "
                      f"got {a.systems!r}", file=sys.stderr)
                return 2
        if a.max_topics is not None and a.max_topics < 1:
            print("refusing: --max-topics must be >= 1", file=sys.stderr)
            return 2
    cfg = _budgets(a)
    if cfg is None:
        return 2
    from navigator.topics.loader import load_split
    split = load_split()
    dry = not a.live
    topics = list(split.dry if dry else split.dev)
    if a.cmd == "run-baseline" and a.max_topics is not None:
        topics = topics[:a.max_topics]
    if a.cmd == "build-lessons":
        if a.seeds < 1:
            print("refusing: --seeds must be >= 1", file=sys.stderr)
            return 2
        print(estimate(cfg, len(topics) * a.seeds, 0, 0))
    else:
        ns = systems or SYSTEMS
        ks = len(seeds) if seeds else cfg.seeds
        n_arc = len({"A"} & set(ns)) * len(topics) * ks
        print(estimate(cfg, n_arc, ("S" in ns) * len(topics) * ks, len(ns) * len(topics) * ks))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    deps = _make_deps(cfg, a.runs_dir, dry)
    if a.cmd == "run-baseline":
        _preflight(cfg)  # before the leak guards spend and before the first unit
    from navigator.systems.arc_runner import SearchAborted
    try:
        rep = _dispatch(a, deps, topics, dry, cfg, systems, seeds)
    except SearchAborted as e:  # transient rate limit, not a leak: finished units stay, rerun resumes
        print(f"{STOPPED}: {e}", file=sys.stderr)
        return 3
    if dry and (summary := context_summary(loop_dir(Path(a.runs_dir), True))):  # size num_ctx (runbook 1a, D89)
        print("largest prompts per stage:\n" + summary)
    if rep.stop_reason == "budget":
        return _stopped(rep, deps)
    if a.cmd == "run-baseline":
        print(f"dev baseline finished in {rep.out}; spent {deps.spend.total:.4f} USD in total")
        if rep.done:
            print(summarize(rep.out, dry))
    return 0


def summarize(out: Path, dry: bool) -> str:
    """Per (system, topic, seed) from the unit files: gap count, degraded flag, judge mean (mean over gaps of the best
    judge score in the shortlist, ok gaps only) and the run's own spend (the judge's spend is in the total)."""
    rows = ["system topic seed | gaps degraded judge_mean run_usd"]
    for g in sorted((out / "gaps").glob("*/*/seed*.json")):
        gap, sc = json.loads(g.read_text()), out / "scores" / g.relative_to(out / "gaps")
        best = []
        if sc.exists():
            d = json.loads(sc.read_text())
            best = [max(m.values(), default=0) for m, ok in zip(d["scores"], d["ok"]) if ok]
        deg = bool(gap.get("degraded_retrieval") or gap.get("nondefault_sources"))
        mean = f"{sum(best) / len(best):.2f}" if best else "-"
        rows.append(f"{gap['system']} {gap['topic']} seed{gap['seed']} | {len(gap['gaps'])} {deg} {mean} "
                    f"{gap.get('cost_usd', 0):.4f}")
    if dry:
        rows.append("note: dry scores are for plumbing only, not results")
    return "\n".join(rows)


def _dispatch(a, deps, topics, dry, cfg, systems=None, seeds=None):
    if a.cmd == "build-lessons":
        return build_dev_seed(deps, dev_topics=topics, seeds=list(range(a.seeds)), runs_dir=a.runs_dir, dry_run=dry,
                              break_lock=a.break_lock)
    return run_dev_baseline(deps, dev_topics=topics, seeds=seeds or list(range(cfg.seeds)), runs_dir=a.runs_dir,
                            dry_run=dry, **({"systems": systems} if systems else {}), new_baseline=a.new_baseline, archive_unfinished=a.archive_unfinished,
                            break_lock=a.break_lock)


if __name__ == "__main__":
    sys.exit(main())
