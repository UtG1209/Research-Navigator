"""The self-improvement loop (Task 16b, spec section 7 rev 2, hard rules 2, 3, 7, 8).

Per round: evaluate the accepted state on DEV topics -> stage failures -> improver view -> regression suite ->
one proposed change -> apply in a COPY -> replay the suite and evaluate the copy's data (main-branch code) ->
gate -> human (only when checks 1-3 pass) -> keep (copy the changed allowlisted file into the real tree) or drop.

Deviation from spec rev 2 (decisions.md): the loop never computes or reads test-topic scores and writes no
per-round held-out log; the frozen round is chosen from dev mean_match alone and the test evaluation happens once, in the
Task 17 report. rounds.jsonl is the scoring-side journal (gain, margin, checks, dev means, SE, spend); the improver
gets only the ImproverView text and fixed-vocabulary rejection reasons.
"""
import json
import logging
import math
import shutil
import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from navigator.isolation import snapshot as _snapshot
from navigator.llm import BudgetExceeded
from navigator.loop.allowlist import (C_CONFIG, DEFAULT_ALLOWLIST, ApplyFailed, DisallowedChange, EmptyDiff,
                                      NotSingleChange, OversizeDiff, _COPIES, apply_diff, build_manifest,
                                      cleanup_copy, safe_path, unlock_copy, verify_unchanged_outside_allowlist)
from navigator.loop.deps import EvalResult, LoopDeps
from navigator.loop.evals import EvalInputMissing, ImproverView, TopicMismatch, ViewLeak, improver_view
from navigator.loop.gate import (VOCABULARY, HumanApprover, count_vetoes, decide, human_summary,
                                 improver_safe_reasons, log_decision)
from navigator.loop.noise import NoiseResult
from navigator.loop.improver import Proposal, ProposalParseError, _check_llm, propose_change
from navigator.loop.regress import add_failures, run_suite
from navigator.loop.state import (OVERRIDES_REL, LoopAlreadyFrozen, StateMismatch, append_round, apply_state,
                                  load_eval, load_states, loop_dir, read_rounds, save_eval, state_hash,
                                  write_frozen_round, write_state)
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.systems.factory import ROOT
from navigator.topics.loader import assert_split_frozen, assert_topics_frozen, load_key_papers, load_split

log = logging.getLogger(__name__)
MAX_ROUNDS = 5

PROPOSAL_UNUSABLE = "proposal unusable"
OUTSIDE_ALLOWLIST = "change outside the allowed files"
NOT_ONE_CHANGE = "proposal was not one change"
NO_DIFF = "proposal had no diff"
DID_NOT_APPLY = "proposal did not apply"
_REJECT = {DisallowedChange: OUTSIDE_ALLOWLIST, NotSingleChange: NOT_ONE_CHANGE, EmptyDiff: NO_DIFF,
           OversizeDiff: NOT_ONE_CHANGE, ApplyFailed: DID_NOT_APPLY}
# every reason the improver may ever be shown: no digits, no scores
FIXED_REASONS = VOCABULARY | {PROPOSAL_UNUSABLE, *_REJECT.values()}


class TopicNotAllowed(ValueError):
    pass


class SpendCapMissing(ValueError):
    pass


@dataclass
class LoopResult:
    dry_run: bool
    rounds_run: int = 0
    kept: list[int] = field(default_factory=list)
    stop_reason: str | None = None
    frozen: dict | None = None


def _preconditions(deps: LoopDeps, dry_run: bool) -> NoiseResult:
    """Fail closed before any LLM spend. The leak guards come last: they are the only check that spends."""
    b = deps.spend.budgets
    if not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0
               for x in (b.per_run_usd, b.per_round_usd, b.total_usd)):
        raise SpendCapMissing("every spend cap (per run, per round, total) must be a finite positive USD amount")
    assert_split_frozen()
    assert_topics_frozen()
    if dry_run:
        log.warning("DRY RUN: key papers may be the unreviewed script proposal; this is not a real loop run")
    for t in load_split().dev:  # the improver only ever sees dev runs, so the dev key papers must be usable
        load_key_papers(t, allow_proposed=dry_run)
    if not dry_run and not list(_snapshot.DEV_SEED.glob("*.jsonl")):
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} has no lessons; C would not build on B")
    deps.judge_frozen()
    noise = deps.noise()  # NoiseProtocolMismatch unless measured for the current dev protocol
    _check_llm(deps.improver_llm(), deps.cfg)  # the agent model, never the judge's (WrongImproverLLM)
    deps.guards()
    return noise


def _evaluate(deps: LoopDeps, out: Path, ov: Path, cp: Path, topics: list[str], seeds: list[int]) -> EvalResult:
    """Dev evaluation of the state in (ov, cp), stored under evals/<state-hash>/ so a resume never re-spends it."""
    sha = state_hash(ov, cp)
    cached = load_eval(out, sha)
    if cached is not None and cached["topics"] == topics and cached["seeds"] == seeds:
        return EvalResult.model_validate(cached)
    res = deps.evaluate(ov, cp, topics, seeds, sha)
    if state_hash(ov, cp) != sha:
        raise StateMismatch("the evaluated override files or C.yaml changed during the evaluation")
    save_eval(out, sha, res.model_dump(mode="json"))
    return res


def _build_view(bundle) -> ImproverView:
    if not bundle:
        raise EvalInputMissing("no runs to report")
    views = [improver_view(f.stage_scores, f.trace, topic_id=f.topic_id, missed_keys=f.missed_keys,
                           false_gaps=f.false_gaps) for f in bundle]
    return ImproverView("\n".join(views))  # only improver_view text; propose_change re-checks every line


def _has_failures(f) -> bool:
    return bool(f.missed_keys or f.false_gaps or f.generic_gaps)


def _proposal(out: Path, n: int, view, deps, prior, repo_root) -> Proposal:
    """The round's proposal, stored so a resumed round re-uses it (same diff, same copy state, cached evals)."""
    p = out / "proposals" / f"round-{n}.json"
    if p.exists():
        return Proposal(**json.loads(p.read_text()))
    prop = propose_change(view, deps.improver_llm(), round_index=n, prior_rejected=prior, repo_root=repo_root,
                          cfg=deps.cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"diff": prop.diff, "rationale": prop.rationale}))
    return prop


def _copy_changed(changed: list[Path], copy: Path, repo_root: Path) -> None:
    """Copy ONLY the changed allowlisted files from the copy into the real tree (or delete them there)."""
    ov_real, c_real = (repo_root / OVERRIDES_REL).resolve(), (repo_root / C_CONFIG).resolve()
    for p in changed:
        rel = Path(p).relative_to(copy).as_posix()
        target = safe_path(rel, DEFAULT_ALLOWLIST, repo_root)
        if not (target.resolve() == c_real or target.resolve().parent == ov_real):
            raise DisallowedChange(f"{rel} is not an override file or C.yaml")
        if Path(p).exists():
            shutil.copyfile(p, target)
        else:
            target.unlink(missing_ok=True)


def _done(out: Path, n: int, outcome: str, reasons: list[str], **extra) -> dict:
    row = {"round": n, "step": "done", "outcome": outcome, "reasons": reasons, **extra}
    append_round(out, row)
    return row


def _round(n, deps, out, repo_root, topics, seeds, noise, prior, approver, dry_run) -> dict:
    ov, cp, suite_dir = repo_root / OVERRIDES_REL, repo_root / C_CONFIG, out / "suite"
    before = _evaluate(deps, out, ov, cp, topics, seeds)
    append_round(out, {"round": n, "step": "baseline", "state": before.state_hash, "dev": before.means()})
    try:
        bundle = deps.stage_failures(before)
        view = _build_view(bundle)
        for f in bundle:
            if _has_failures(f):
                add_failures(f.stage_scores, f.run_dir, suite_dir, missed_keys=f.missed_keys,
                             false_gaps=f.false_gaps, topic_id=f.topic_id, generic_gaps=f.generic_gaps)
        prop = _proposal(out, n, view, deps, prior, repo_root)
    except (ViewLeak, TopicMismatch, EvalInputMissing, ProposalParseError) as e:
        log.info("round %d skipped: %s", n, type(e).__name__)
        return _done(out, n, "skipped", [PROPOSAL_UNUSABLE], error=type(e).__name__)
    n_cases = len(list((suite_dir / "cases").glob("*.json")))
    dest = Path(tempfile.gettempdir()) / f"improver-{uuid.uuid4().hex[:12]}"
    try:
        try:
            changed = apply_diff(prop.diff, repo_root, dest=dest)  # verified while locked, inside apply_diff
        except tuple(_REJECT) as e:
            reason = next(r for k, r in _REJECT.items() if isinstance(e, k))
            return _done(out, n, "rejected", [reason], error=type(e).__name__)
        copy = dest.resolve()
        unlock_copy(copy)
        manifest = build_manifest(copy)
        cov, ccp = copy / OVERRIDES_REL, copy / C_CONFIG
        verify_unchanged_outside_allowlist(copy, manifest)
        suite = run_suite(suite_dir, lambda case: deps.replay_case(case, cov, ccp))
        verify_unchanged_outside_allowlist(copy, manifest)
        after = _evaluate(deps, out, cov, ccp, topics, seeds)
        verify_unchanged_outside_allowlist(copy, manifest)
        kw = dict(k=deps.cfg.loop.gate_k, expected_cases=n_cases, allow_empty_suite=n == 1)
        decision = decide(before.scores(), after.scores(), noise, suite, None, **kw)
        human = None
        if decision.needs_human:  # only once checks 1-3 passed; a human approve never overrides a failed check
            human = approver.ask(human_summary(prop.diff, prop.rationale, decision.checks))
            decision = decide(before.scores(), after.scores(), noise, suite, human, **kw)
        verify_unchanged_outside_allowlist(copy, manifest)
        log_decision(out / "vetoes.jsonl", n, decision, human, prop.diff)
        outcome = "kept" if decision.keep else "vetoed" if human == "veto" else "dropped"
        details = {"gain": decision.gain, "margin": decision.margin, "checks": decision.checks,
                   "before": before.means(), "after": after.means(), "se": dict(noise.se_by_metric),
                   "before_state": before.state_hash, "after_state": after.state_hash, "n_cases": suite.n_cases,
                   "suite_failed": len(suite.failed), "human": human,
                   "spend": {"round": deps.spend.round, "total": deps.spend.total}}
        if dry_run:
            return _done(out, n, "dry", improver_safe_reasons(decision), would_keep=decision.keep, **details)
        if decision.keep:
            write_state(out, n, cov, ccp, after.means(), topics)  # snapshot first: a crash here is resumable
            _copy_changed(changed, copy, repo_root)
            if state_hash(ov, cp) != after.state_hash:
                raise StateMismatch("real tree after the copy does not equal the kept state")
        return _done(out, n, outcome, improver_safe_reasons(decision), **details)
    finally:
        if dest.resolve() in _COPIES:
            cleanup_copy(dest)


def _reconcile(out: Path, repo_root: Path, done: dict) -> None:
    """Resume: finish a kept round whose state was snapshotted but not yet applied, then check that the real tree
    equals the last accepted state (fail closed on any other drift)."""
    states = load_states(out)
    for s in states:
        if s["round"] > 0 and s["round"] not in done:
            apply_state(out / "states" / f"round-{s['round']}", repo_root)
            done[s["round"]] = _done(out, s["round"], "kept", ["all checks passed and human approved"], resumed=True)
    if states and state_hash(repo_root / OVERRIDES_REL, repo_root / C_CONFIG) != states[-1]["sha256"]:
        raise StateMismatch("the real override files or C.yaml differ from the last accepted state")


def _counts(out: Path, rows: list[dict]) -> dict:
    done = [r for r in rows if r["step"] == "done"]
    dropped = Counter(x for r in done if r["outcome"] in ("dropped", "rejected", "skipped") for x in r["reasons"])
    return {"rounds_run": len(done), "kept": sum(r["outcome"] == "kept" for r in done),
            "dropped_by_reason": dict(dropped), "vetoed": count_vetoes(out / "vetoes.jsonl")}


def run_loop(deps: LoopDeps, *, rounds: int = 5, dry_run: bool = True, approver: HumanApprover, runs_dir: Path,
             topics: list[str] | None = None, repo_root: Path = ROOT) -> LoopResult:
    """Dev topics only (dry topics in a dry run, which runs exactly one round under runs_dir/dry/ and never
    writes states/, frozen_round.json or the real overrides). Resumes from rounds.jsonl; refuses a frozen loop."""
    split = load_split()
    allowed = split.dry if dry_run else split.dev
    topics = list(allowed) if topics is None else list(topics)
    if not topics or not set(topics) <= set(allowed):
        raise TopicNotAllowed(f"loop topics must be {'dry' if dry_run else 'dev'} topics: {topics}")
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be between 1 and {MAX_ROUNDS}, got {rounds!r}")
    rounds = 1 if dry_run else rounds
    out, repo_root = loop_dir(runs_dir, dry_run), Path(repo_root)
    if (out / "frozen_round.json").exists():
        raise LoopAlreadyFrozen(f"{out / 'frozen_round.json'} exists: the loop is finished")
    noise = _preconditions(deps, dry_run)
    seeds = list(range(deps.cfg.seeds))
    rows = read_rounds(out)
    done = {r["round"]: r for r in rows if r["step"] == "done"}
    stopped = next((r["reason"] for r in rows if r["step"] == "stopped"), None)
    if not dry_run:
        _reconcile(out, repo_root, done)
    res = LoopResult(dry_run=dry_run, stop_reason=stopped)
    ov, cp = repo_root / OVERRIDES_REL, repo_root / C_CONFIG
    try:
        if stopped is None:
            deps.spend.new_round()
            base = _evaluate(deps, out, ov, cp, topics, seeds)
            if not dry_run and not load_states(out):
                write_state(out, 0, ov, cp, base.means(), topics)
        for n in range(1, rounds + 1):
            if stopped is not None:
                break
            if n in done:
                continue
            deps.spend.new_round()
            prior = [x for r in sorted(done.values(), key=lambda r: r["round"]) if r["outcome"] != "kept"
                     for x in r["reasons"] if x in FIXED_REASONS]
            done[n] = _round(n, deps, out, repo_root, topics, seeds, noise, list(dict.fromkeys(prior)), approver,
                             dry_run)
    except BudgetExceeded as e:
        log.warning("loop stopped by the spend cap: %s", e)
        append_round(out, {"round": max(done, default=0) + 1, "step": "stopped", "reason": "budget"})
        res.stop_reason = "budget"
    res.rounds_run = len(done)
    res.kept = sorted(n for n, r in done.items() if r["outcome"] == "kept")
    if not dry_run and load_states(out):
        res.frozen = write_frozen_round(out, load_states(out), _counts(out, read_rounds(out)))
    return res
