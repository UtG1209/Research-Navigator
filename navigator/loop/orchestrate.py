"""The self-improvement loop (Task 16b, spec section 7 rev 2, hard rules 2, 3, 7, 8).

Per round: evaluate the accepted state -> stage failures -> improver view -> regression suite (capped growth) ->
one proposed change -> apply in a COPY -> replay the suite under the accepted state and the copy (a case blocks
only if it regresses) -> evaluate the copy's data with main-branch code -> gate -> human (only when checks 1-3
pass) -> keep (copy the changed allowlisted file into the real tree) or drop.

Topics: a live run uses all of split.dev; a dry run uses split.dry, and the improver may then see dev or dry runs
(topics.allowed_topic_set). Test topics are never reachable.

Deviation from spec rev 2 (decisions.md D48): the loop never computes or reads test-topic scores and writes no
per-round held-out log; the frozen round is chosen from dev mean_match alone and the test evaluation happens once,
in the Task 17 report. rounds.jsonl is the scoring-side journal (gain, margin, checks, dev means, SE, spend,
per-case replay results); the improver gets only the ImproverView text and fixed-vocabulary rejection reasons.

Budget (D51): a BudgetExceeded never freezes the loop. It is recorded with its scope and the loop stays resumable;
the loop freezes itself only when every requested round has run, or when the operator runs finish_loop.
Protocol (D52): runs_dir/protocol.json is written at the first start; a later start with another protocol raises
ProtocolChanged, and every evaluation or replay cache sits under a directory named by the protocol hash.
"""
import hashlib
import json
import logging
import shutil
import tempfile
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from navigator.isolation import snapshot as _snapshot
from navigator.llm import BudgetExceeded
from navigator.loop.allowlist import (ALLOWED_CONFIG_KEYS, C_CONFIG, DEFAULT_ALLOWLIST, ApplyFailed,
                                      DisallowedChange, EmptyDiff, NotSingleChange, OversizeDiff, _COPIES,
                                      apply_diff, build_manifest, check_yaml_keys, cleanup_copy, safe_path,
                                      unlock_copy, verify_unchanged_outside_allowlist)
from navigator.loop.deps import EvalResult, LoopDeps, agent_state_meta
from navigator.loop.evals import EvalInputMissing, ImproverView, TopicMismatch, ViewLeak, improver_view
from navigator.loop.gate import (METRICS, VOCABULARY, HumanApprover, count_vetoes, decide, human_summary,
                                 improver_safe_reasons, log_decision)
from navigator.loop.improver import Proposal, ProposalParseError, _check_llm, propose_change
from navigator.loop.noise import NoiseResult
from navigator.loop.ledger import LedgerRow, append_row, read_rows
from navigator.loop.regress import CaseOutcome, RegressionCase, add_failures, case_id, run_regression
from navigator.loop.state import (OVERRIDES_REL, LoopAlreadyFrozen, ProtocolChanged,
                                  SpendCapMissing, StateMismatch, append_round, apply_state, atomic_write_text,
                                  budget_scope, check_caps, check_protocol, load_eval, load_states, loop_dir,
                                  loop_lock, read_rounds, restore_spend, save_eval, save_spend, state_hash,
                                  write_frozen_round, write_state)
from navigator.systems.arc_runner import EmptyLessonsStore, LeakRisk, SearchAborted
from navigator.systems.factory import ROOT
from navigator.topics.loader import (TopicNotAllowed, allowed_topic_set, assert_split_frozen, assert_topics_frozen,
                                     load_key_papers, load_split)

__all__ = ["run_loop", "finish_loop", "LoopResult", "TopicNotAllowed", "SpendCapMissing", "ProtocolChanged",
           "FIXED_REASONS"]
log = logging.getLogger(__name__)
MAX_ROUNDS = 5

PROPOSAL_UNUSABLE = "proposal unusable"
OUTSIDE_ALLOWLIST = "change outside the allowed files"
NOT_ONE_CHANGE = "proposal was not one change"
NO_DIFF = "proposal had no diff"
DID_NOT_APPLY = "proposal did not apply"
REPLAY_UNAVAILABLE = "regression replay unavailable"
_REJECT = {DisallowedChange: OUTSIDE_ALLOWLIST, NotSingleChange: NOT_ONE_CHANGE, EmptyDiff: NO_DIFF,
           OversizeDiff: NOT_ONE_CHANGE, ApplyFailed: DID_NOT_APPLY}
# every reason the improver may ever be shown: no digits, no scores
FIXED_REASONS = VOCABULARY | {PROPOSAL_UNUSABLE, REPLAY_UNAVAILABLE, *_REJECT.values()}
_CHECK_ORDER = {"key_paper_kept": 0, "gap_not_already_addressed": 1, "gap_specific": 2}


@dataclass
class LoopResult:
    dry_run: bool
    rounds_run: int = 0
    kept: list[int] = field(default_factory=list)
    stop_reason: str | None = None
    stop_scope: str | None = None
    frozen: dict | None = None
    replay_check: str | None = None  # dry run only: ok | unavailable | not_exercised (go/no-go, final review I5)


# ---------------- spend across invocations (M-6) ----------------

def _restore_spend(deps: LoopDeps, out: Path) -> None:
    restore_spend(deps.spend, out)


def _save_spend(deps: LoopDeps, out: Path) -> None:
    save_spend(deps.spend, out)


# ---------------- preconditions and protocol ----------------

def _preconditions(deps: LoopDeps, dry_run: bool, topics: list[str], out: Path, repo_root: Path) -> NoiseResult:
    """Every free check, failing closed before any LLM spend. The leak guards (they spend) are NOT here: run_loop
    calls them after the protocol check and _reconcile, inside its budget handling (N-4, N-6)."""
    check_caps(deps.spend.budgets)
    assert_split_frozen()
    assert_topics_frozen()
    if dry_run:
        log.warning("DRY RUN: key papers may be the unreviewed script proposal and an empty lessons store is "
                    "allowed; this is not a real loop run")
    for t in load_split().dev:  # the dev key papers must be usable (reviewed in a live run)
        load_key_papers(t, allow_proposed=dry_run)
    if not dry_run and not _snapshot.has_frozen_store():
        raise EmptyLessonsStore(f"{_snapshot.DEV_SEED} has no lessons; C would not start from the frozen dev store")
    deps.check_inputs(topics)  # topic allowed and key papers available, before the baseline is paid for (I-1)
    deps.judge_frozen()
    noise = deps.noise(agent_state_meta(out, repo_root))  # NoiseProtocolMismatch unless measured for this protocol
    # and on this agent state (initial C.yaml, start state, lessons manifest)
    _check_llm(deps.improver_llm(), deps.cfg)  # the agent model, never the judge's (WrongImproverLLM)
    return noise


def _protocol(deps: LoopDeps, out: Path, repo_root: Path, topics: list[str], seeds: list[int]) -> str:
    """Write protocol.json at the first start, compare on every later one; returns the protocol hash prefix."""
    c0 = out / "states" / "round-0" / "C.yaml"  # the INITIAL C.yaml: a kept change must not look like drift
    c0 = c0 if c0.exists() else repo_root / C_CONFIG
    cfg = deps.cfg
    proto = {**deps.protocol(), "c_yaml_initial_sha256": hashlib.sha256(c0.read_bytes()).hexdigest(),
             "agent": cfg.agent.model_dump(mode="json", exclude={"tpm", "tpd", "rpm"}),  # rate limits: operational
             "judge": cfg.judge.model_dump(mode="json", exclude={"tpm", "tpd", "rpm"}),
             "seeds_per_evaluation": len(seeds), "topics": list(topics), "metrics": list(METRICS),
             "gate_k": cfg.loop.gate_k, "max_new_cases_per_round": cfg.loop.max_new_cases_per_round,
             "max_suite_cases": cfg.loop.max_suite_cases, "rounds_cap": MAX_ROUNDS}
    if cfg.loop.real_label_guard:  # (noise_meta lists 4 metrics then; this key is what separates the protocols) only when on, so existing protocol.json files stay valid
        proto["real_label_guard"] = True
    return check_protocol(out / "protocol.json", proto)


# ---------------- evaluation and regression ----------------

def _evaluate(deps: LoopDeps, out: Path, ph: str, ov: Path, cp: Path, topics: list[str],
              seeds: list[int]) -> tuple[str, EvalResult]:
    """(state sha256, dev evaluation), stored under evals/<protocol>/<state>/ so a resume never re-spends it and
    no cache crosses protocols."""
    sha = state_hash(ov, cp)
    tag = f"{ph}/{sha}"
    cached = load_eval(out, tag)
    if cached is not None and cached["topics"] == topics and cached["seeds"] == seeds:
        return sha, EvalResult.model_validate(cached)
    try:
        res = deps.evaluate(ov, cp, topics, seeds, tag)
    finally:
        _save_spend(deps, out)
    if state_hash(ov, cp) != sha:
        raise StateMismatch("the evaluated override files or C.yaml changed during the evaluation")
    save_eval(out, tag, res.model_dump(mode="json"))
    return sha, res


def _accepted_replay(deps, out: Path, ph: str, sha: str, ov: Path, cp: Path):
    """Replay under the ACCEPTED state, cached per (protocol, accepted state, case id); errors are not cached."""
    def fn(case: RegressionCase) -> CaseOutcome:
        f = out / "evals" / ph / sha / "accepted_replays" / f"{case.case_id}.json"
        if f.exists():
            try:
                return CaseOutcome.model_validate_json(f.read_text())
            except ValueError:
                log.warning("torn accepted-replay record %s: replaying the case again", f)
        res = deps.replay_case(case, ov, cp, f"{ph}/{sha}")
        atomic_write_text(f, res.model_dump_json())
        return res
    return fn


def _add_cases(bundle, suite_dir: Path, cfg, allowed: frozenset[str]) -> int:
    """Add at most loop.max_new_cases_per_round NEW cases (and never past loop.max_suite_cases), chosen in a fixed
    order: stage, then rank, then check, then run order. Returns the number added."""
    existing = {p.stem for p in (suite_dir / "cases").glob("*.json")}
    limit = max(0, min(cfg.loop.max_new_cases_per_round, cfg.loop.max_suite_cases - len(existing)))
    cand = []
    for i, f in enumerate(bundle):
        cand += [(5, r, "key_paper_kept", i, k) for r, k in enumerate(f.missed_keys, 1)]
        cand += [(8, g[0], "gap_not_already_addressed", i, g) for g in f.false_gaps]
        cand += [(8, r, "gap_specific", i, t) for r, t in enumerate(f.generic_gaps, 1)]
    cand.sort(key=lambda c: (c[0], c[1], _CHECK_ORDER[c[2]], c[3]))
    chosen = []
    for c in cand:
        target = c[4][1] if c[2] == "gap_not_already_addressed" else c[4]
        cid = case_id(bundle[c[3]].topic_id, c[2], target)
        if cid in existing or cid in {x[0] for x in chosen}:
            continue
        if len(chosen) >= limit:
            break
        chosen.append((cid, c))
    added = 0
    for i, f in enumerate(bundle):
        mine = [c for _, c in chosen if c[3] == i]
        if not mine:
            continue
        added += len(add_failures(
            f.stage_scores, f.run_dir, suite_dir, topic_id=f.topic_id, allowed_topics=allowed,
            missed_keys=[c[4] for c in mine if c[2] == "key_paper_kept"],
            false_gaps=[c[4] for c in mine if c[2] == "gap_not_already_addressed"],
            generic_gaps=[c[4] for c in mine if c[2] == "gap_specific"]))
    return added


def _build_view(bundle, allowed: frozenset[str]) -> ImproverView:
    if not bundle:
        raise EvalInputMissing("no runs to report")
    views = [improver_view(f.stage_scores, f.trace, topic_id=f.topic_id, missed_keys=f.missed_keys,
                           false_gaps=f.false_gaps, allowed_topics=allowed) for f in bundle]
    return ImproverView("\n".join(views))  # only improver_view text; propose_change re-checks every line


def _proposal(out: Path, n: int, view, deps, prior, repo_root) -> Proposal:
    """The round's proposal, stored so a resumed round re-uses it (same diff, same copy state, cached evals)."""
    p = out / "proposals" / f"round-{n}.json"
    if p.exists():
        try:
            return Proposal(**json.loads(p.read_text()))
        except (ValueError, TypeError):
            log.warning("torn proposal record %s: asking the improver again", p)
    deps.spend.new_run()  # the improver call is not charged to the last run's per-run bucket (M-5)
    prop = propose_change(view, deps.improver_llm(), round_index=n, prior_rejected=prior, repo_root=repo_root,
                          cfg=deps.cfg)
    atomic_write_text(p, json.dumps({"diff": prop.diff, "rationale": prop.rationale,
                                    "direction": prop.direction}))
    return prop


def _copy_changed(changed: list[Path], copy: Path, repo_root: Path) -> None:
    """Copy ONLY the changed allowlisted files from the copy into the real tree (or delete them there). A symlinked
    source is refused and C.yaml is re-checked against the allowed keys and bounds at copy time (M-9)."""
    ov_real, c_real = (repo_root / OVERRIDES_REL).resolve(), (repo_root / C_CONFIG).resolve()
    for p in changed:
        p = Path(p)
        rel = p.relative_to(copy).as_posix()
        target = safe_path(rel, DEFAULT_ALLOWLIST, repo_root)
        if not (target.resolve() == c_real or target.resolve().parent == ov_real):
            raise DisallowedChange(f"{rel} is not an override file or C.yaml")
        if p.is_symlink():
            raise DisallowedChange(f"{rel} is a symlink in the copy; not copying")
        if target.resolve() == c_real:
            check_yaml_keys(target.read_text(), p.read_text(), ALLOWED_CONFIG_KEYS)
        if p.exists():
            shutil.copyfile(p, target)
        else:
            target.unlink(missing_ok=True)


def _done(out: Path, n: int, outcome: str, reasons: list[str], **extra) -> dict:
    row = {"round": n, "step": "done", "outcome": outcome, "reasons": reasons, **extra}
    append_round(out, row)
    return row


def _human(out: Path, n: int, diff: str, approver: HumanApprover, summary: str) -> str:
    """The human's answer for (round, diff sha256), stored BEFORE the decision is logged; a resume reuses it."""
    sha = hashlib.sha256(diff.encode()).hexdigest()
    for r in read_rounds(out):
        if r["step"] == "human" and r["round"] == n and r["diff_sha256"] == sha:
            return r["answer"]
    answer = approver.ask(summary)
    append_round(out, {"round": n, "step": "human", "answer": answer, "diff_sha256": sha})
    return answer


def _round(n, deps, out, ph, repo_root, topics, seeds, noise, prior, approver, dry_run, allowed) -> dict:
    ov, cp, suite_dir = repo_root / OVERRIDES_REL, repo_root / C_CONFIG, out / "suite"
    before_sha, before = _evaluate(deps, out, ph, ov, cp, topics, seeds)
    append_round(out, {"round": n, "step": "baseline", "state": before_sha, "dev": before.means()})
    try:
        bundle = deps.stage_failures(before)
        view = _build_view(bundle, allowed)
        _add_cases(bundle, suite_dir, deps.cfg, allowed)
        prop = _proposal(out, n, view, deps, prior, repo_root)
    except (ViewLeak, TopicMismatch, EvalInputMissing, ProposalParseError) as e:
        log.info("round %d skipped: %s", n, type(e).__name__)
        return _done(out, n, "skipped", [PROPOSAL_UNUSABLE], error=type(e).__name__)
    n_cases = len(list((suite_dir / "cases").glob("*.json")))  # every case on disk is selected for replay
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
        after_sha = state_hash(cov, ccp)
        suite = run_regression(suite_dir, _accepted_replay(deps, out, ph, before_sha, ov, cp),
                               lambda case: deps.replay_case(case, cov, ccp, f"{ph}/{after_sha}"))
        if dry_run:  # go/no-go: can ARC replay one stage from a snapshot at all? (final review I5)
            check = "unavailable" if suite.unavailable else "ok" if suite.n_cases else "not_exercised"
            append_round(out, {"round": n, "step": "replay_check", "result": check, "n_cases": suite.n_cases})
        verify_unchanged_outside_allowlist(copy, manifest)
        common = {"before_state": before_sha, "after_state": after_sha, "n_cases": suite.n_cases,
                  "cases": suite.cases}
        if suite.unavailable:  # fail closed and loud: never a silent pass, never a silent null result
            for c in suite.cases:
                if c["case_id"] in suite.unavailable:
                    log.warning("round %d: regression replay unavailable for case %s (%s): %s", n, c["case_id"],
                                c["check"], c["error"])
            return _done(out, n, "dropped", [REPLAY_UNAVAILABLE], **common)
        _, after = _evaluate(deps, out, ph, cov, ccp, topics, seeds)
        verify_unchanged_outside_allowlist(copy, manifest)
        kw = dict(k=deps.cfg.loop.gate_k, expected_cases=n_cases, allow_empty_suite=n == 1,
                  real_label_guard=deps.cfg.loop.real_label_guard)
        decision = decide(before.scores(), after.scores(), noise, suite, None, **kw)
        human = None
        if decision.needs_human:  # only once checks 1-3 passed; a human approve never overrides a failed check
            human = _human(out, n, prop.diff, approver, human_summary(prop.diff, prop.rationale, decision.checks))
            decision = decide(before.scores(), after.scores(), noise, suite, human, **kw)
        verify_unchanged_outside_allowlist(copy, manifest)
        log_decision(out / "vetoes.jsonl", n, decision, human, prop.diff)
        sha = hashlib.sha256(prop.diff.encode()).hexdigest()
        if not any((r.round, r.diff_sha256) == (n, sha) for r in read_rows(out / "ledger.jsonl")):  # resume-safe
            append_row(out / "ledger.jsonl", LedgerRow(  # dev gain only
                round=n, direction=prop.direction, diff_sha256=sha, kept=decision.keep, gain=decision.gain,
                path=", ".join(sorted(str(Path(c).relative_to(copy)) if Path(c).is_relative_to(copy) else str(c)
                                      for c in changed)), reasons=improver_safe_reasons(decision)))
        outcome = "kept" if decision.keep else "vetoed" if human == "veto" else "dropped"
        details = {"gain": decision.gain, "margin": decision.margin, "checks": decision.checks,
                   "before": before.means(), "after": after.means(), "se": dict(noise.se_by_metric),
                   "suite_regressed": len(suite.failed), "human": human,
                   "spend": {"round": deps.spend.round, "total": deps.spend.total}, **common}
        if dry_run:
            return _done(out, n, "dry", improver_safe_reasons(decision), would_keep=decision.keep, **details)
        if decision.keep:
            write_state(out, n, cov, ccp, after.means(), topics)  # snapshot first: a crash here is resumable
            _copy_changed(changed, copy, repo_root)
            if state_hash(ov, cp) != after_sha:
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
            "dropped_by_reason": dict(dropped), "vetoed": count_vetoes(out / "vetoes.jsonl"),
            "budget_stops": sum(r["step"] == "stopped" for r in rows)}


def finish_loop(runs_dir: Path, break_lock: bool = False) -> dict:
    """Operator action (CLI --finish --confirm-live): freeze the best state so far by the frozen-round rule (argmax
    dev mean_match, ties earliest), writing frozen_round.json once. Spends nothing. Holds the loop lock."""
    out = loop_dir(runs_dir, False)
    with loop_lock(out, break_lock):
        if (out / "frozen_round.json").exists():
            raise LoopAlreadyFrozen(f"{out / 'frozen_round.json'} exists: the loop is finished")
        states = load_states(out)
        if not states:
            raise ValueError(f"{out} has no accepted state yet: nothing to freeze")
        return write_frozen_round(out, states, _counts(out, read_rounds(out)))


def run_loop(deps: LoopDeps, *, rounds: int = 5, dry_run: bool = True, approver: HumanApprover, runs_dir: Path,
             topics: list[str] | None = None, repo_root: Path = ROOT, break_lock: bool = False,
             _topics_override_for_tests: list[str] | None = None) -> LoopResult:
    """A live run always uses the full split.dev (the noise protocol assumes it); a dry run uses split.dry (or a
    dry subset via topics), runs exactly one round under runs_dir/dry/ and never writes states/, frozen_round.json
    or the real tree. Resumes from rounds.jsonl; refuses a frozen loop."""
    split = load_split()
    pool = split.dry if dry_run else split.dev
    if topics is not None and not dry_run:
        raise TopicNotAllowed("a live run always uses the full dev topic list; topics is for dry runs only")
    chosen = _topics_override_for_tests if _topics_override_for_tests is not None else topics
    topics = list(pool) if chosen is None else list(chosen)
    if not topics or not set(topics) <= set(pool):
        raise TopicNotAllowed(f"loop topics must be {'dry' if dry_run else 'dev'} topics: {topics}")
    allowed = allowed_topic_set(dry_run)
    if type(rounds) is not int or not 1 <= rounds <= MAX_ROUNDS:
        raise ValueError(f"rounds must be between 1 and {MAX_ROUNDS}, got {rounds!r}")
    rounds = 1 if dry_run else rounds
    out, repo_root = loop_dir(runs_dir, dry_run), Path(repo_root)
    with loop_lock(out, break_lock):
        return _run(deps, rounds, dry_run, approver, out, repo_root, topics, allowed)


def _run(deps, rounds, dry_run, approver, out, repo_root, topics, allowed) -> LoopResult:
    if (out / "frozen_round.json").exists():
        raise LoopAlreadyFrozen(f"{out / 'frozen_round.json'} exists: the loop is finished")
    _restore_spend(deps, out)
    noise = _preconditions(deps, dry_run, topics, out, repo_root)
    seeds = list(range(deps.cfg.seeds))
    ph = _protocol(deps, out, repo_root, topics, seeds)  # free: a refused resume spends nothing (N-4)
    rows = read_rounds(out)
    done = {r["round"]: r for r in rows if r["step"] == "done"}
    if not dry_run:
        _reconcile(out, repo_root, done)
    res = LoopResult(dry_run=dry_run)
    ov, cp = repo_root / OVERRIDES_REL, repo_root / C_CONFIG
    n = 0
    try:
        deps.spend.new_run()
        deps.guards()  # the only spending precondition, last; a cap hit here is a clean budget stop (N-6)
        deps.spend.new_round()
        _, base = _evaluate(deps, out, ph, ov, cp, topics, seeds)
        if not dry_run and not load_states(out):
            write_state(out, 0, ov, cp, base.means(), topics)
        for n in range(1, rounds + 1):
            if n in done:
                continue
            deps.spend.new_round()
            prior = [x for r in sorted(done.values(), key=lambda r: r["round"]) if r["outcome"] != "kept"
                     for x in r["reasons"] if x in FIXED_REASONS]
            done[n] = _round(n, deps, out, ph, repo_root, topics, seeds, noise, list(dict.fromkeys(prior)),
                             approver, dry_run, allowed)
            _save_spend(deps, out)
    except BudgetExceeded as e:  # never freezes: recorded, resumable (D51)
        res.stop_reason, res.stop_scope = "budget", budget_scope(e)
        log.warning("loop stopped by the %s spend cap in round %d: %s", res.stop_scope, n, e)
        append_round(out, {"round": n, "step": "stopped", "reason": "budget", "scope": res.stop_scope})
    except SearchAborted as e:  # a rate limit, not a leak: nothing in leak_events.jsonl, resumable
        res.stop_reason = "search_aborted"
        log.warning("loop stopped in round %d: %s", n, e)
        append_round(out, {"round": n, "step": "stopped", "reason": "search_aborted"})
    except LeakRisk as e:
        with (out / "leak_events.jsonl").open("a") as f:
            f.write(json.dumps({"round": n, "error": type(e).__name__, "message": str(e)[:500],
                                "time": datetime.now(timezone.utc).isoformat()}) + "\n")
        e.add_note(f"loop aborted: leak event recorded in {out / 'leak_events.jsonl'}")
        raise
    finally:
        _save_spend(deps, out)
    res.rounds_run = len(done)
    res.kept = sorted(k for k, r in done.items() if r["outcome"] == "kept")
    if dry_run:
        checks = [r["result"] for r in read_rounds(out) if r["step"] == "replay_check"]
        res.replay_check = checks[-1] if checks else "not_exercised"  # no replay reached: not verified
    if not dry_run and res.stop_reason is None and all(k in done for k in range(1, rounds + 1)):
        res.frozen = write_frozen_round(out, load_states(out), _counts(out, read_rounds(out)))
    return res
