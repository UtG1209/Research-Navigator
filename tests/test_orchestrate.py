"""Loop orchestrator (Task 16b), with fakes only: no network, no Docker, no real LLM."""
import ast
import json
from collections import Counter
import math
import re
from pathlib import Path

import pytest

from tests.conftest import write_store

from navigator.config.loader import Budgets, load_config
from navigator.llm import LLM, BudgetExceeded, SpendTracker
from navigator.loop import allowlist, orchestrate
from navigator.loop import __main__ as cli
from navigator.loop.allowlist import ProtectedFileChanged, _unlock_tree, build_manifest
from navigator.loop.deps import EvalResult, RunEval, RunFailures
from navigator.loop.evals import ImproverView
from navigator.loop.gate import ScriptedApprover, VOCABULARY
from navigator.loop.noise import NoiseProtocolMismatch, NoiseResult
from navigator.loop.orchestrate import FIXED_REASONS, SpendCapMissing, TopicNotAllowed, run_loop
from navigator.loop.regress import CaseOutcome
from navigator.loop.state import LoopAlreadyFrozen, read_rounds
from navigator.loop.trace import StageTrace, load_trace
from navigator.scoring.freeze import JudgeNotFrozen
from navigator.topics.loader import KeyPapersNotReviewed, SplitChanged, TopicsChanged, load_split, topic_area
from navigator.types import Gap, StageScores

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")
SPLIT = load_split()
DEV1 = SPLIT.dev[:1]
OVR = "navigator/loop/overrides/synthesis.md"
NEW_DIFF = f"--- /dev/null\n+++ b/{OVR}\n@@ -0,0 +1 @@\n+Prefer specific gaps.\n"
EDIT_DIFF = f"--- a/{OVR}\n+++ b/{OVR}\n@@ -1 +1 @@\n-Prefer specific gaps.\n+Prefer very specific gaps.\n"
BAD_DIFF = "--- a/navigator/loop/gate.py\n+++ b/navigator/loop/gate.py\n@@ -1 +1 @@\n-G = 1\n+G = 2\n"
BASE = {"mean_match": 5.37, "false_gap_rate": 0.1, "specificity": 0.9}
BETTER = {**BASE, "mean_match": 6.37}
SLIGHT = {**BASE, "mean_match": 5.47}  # gain 0.1, margin 2 x 0.1


def reply(diff):
    return f"Ask stage 8 for named methods.\n\n```diff\n{diff}```\n"


class Transport:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []

    def __call__(self, spec, system, user, seed, params):
        self.calls.append(user)
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, BaseException):
            raise r
        return r, 10, 10, "stop"


def make_run(run_dir: Path, topic: str, seed: int) -> Path:
    area = topic_area(topic)
    for d in ("snap/stage-04", "snap/stage-07"):
        (run_dir / d).mkdir(parents=True, exist_ok=True)
        (run_dir / d / "x.json").write_text("{}")
    (run_dir / "checkpoint.json").write_text(json.dumps({"system": "C", "topic": area, "seed": seed,
                                                         "snapshot": "snap", "completed": [], "spent_usd": 0}))
    rec = StageTrace(stage=5, inputs={"topic": area}, outputs={"shortlist": []}, tool_calls=[], cost_usd=0.0)
    (run_dir / "trace.jsonl").write_text(rec.model_dump_json() + "\n")
    return run_dir


class FakeDeps:
    def __init__(self, tmp_path, replies=(reply(NEW_DIFF),), metrics=None, failures=None, replay_pass=True,
                 budgets=None):
        self.cfg, self.tmp = CFG, tmp_path
        self.spend = SpendTracker(budgets or CFG.budgets)
        self.transport = Transport(replies)
        self.llm = LLM(CFG.agent, tracker=self.spend, transport=self.transport)
        self.metrics = metrics or {None: BASE, "Prefer specific gaps.\n": BETTER}
        self.failures = failures or (lambda i, run: ([], []))  # (missed keys, false gaps) per stage_failures call
        self.replay_pass = replay_pass
        self.eval_calls, self.replay_calls, self.events, self.n_failures = [], [], [], 0
        self.guard_error = self.judge_error = self.noise_error = self.input_error = None
        self.on_evaluate = None
        self.proto = {"base_yaml_sha256": "b", "judge_prompt_sha256": "j", "frozen_json_sha256": "f"}
        self.input_checks = []

    def check_inputs(self, topics):
        self.input_checks.append(list(topics))
        if self.input_error:
            raise self.input_error

    def protocol(self):
        return dict(self.proto)

    def guards(self):
        self.events.append("guards")
        self.spend.check("guards")  # the real guards make agent LLM calls
        if self.guard_error:
            raise self.guard_error

    def judge_frozen(self):
        if self.judge_error:
            raise self.judge_error

    def noise(self, agent_state):
        self.agent_state = agent_state
        if self.noise_error:
            raise self.noise_error
        return NoiseResult(se=0.1, repeat_means=[5.0, 5.2, 5.4], seeds=[1000, 1001, 1002], n=3, sd=0.2, mean=5.2,
                           se_by_metric={"mean_match": 0.1, "false_gap_rate": 0.01, "specificity": 0.01})

    def improver_llm(self):
        return self.llm

    def evaluate(self, overrides_dir, config_path, topics, seeds, tag):
        self.spend.check("evaluate")
        self.eval_calls.append(tag)
        self.events.append(("evaluate", Path(config_path)))
        if self.on_evaluate:
            self.on_evaluate(Path(overrides_dir), Path(config_path))
        syn = Path(overrides_dir) / "synthesis.md"
        m = self.metrics.get(syn.read_text() if syn.exists() else None, BASE)
        runs = [RunEval(topic=t, seed=s, run_dir=str(make_run(self.tmp / "fake_runs" / tag / t / f"s{s}", t, s)),
                        n_gaps=1, metrics=m, gaps=[Gap(text="gap one", rank=1)], false_gap_flags=[False],
                        specific_flags=[True]) for t in topics for s in seeds]
        return EvalResult(state_hash=tag, topics=list(topics), seeds=list(seeds), runs=runs)

    def stage_failures(self, ev):
        i, self.n_failures = self.n_failures, self.n_failures + 1
        out = []
        for r in ev.runs:
            missed, false = self.failures(i, r)
            out.append(RunFailures(topic_id=r.topic, run_dir=Path(r.run_dir), trace=load_trace(Path(r.run_dir)),
                                   stage_scores=StageScores(screening_recall=0.5 if missed else 1.0,
                                                            false_gap_rate=1.0 if false else 0.0, specific_rate=1.0,
                                                            n_gaps=1),
                                   missed_keys=missed, false_gaps=false, generic_gaps=[]))
        return out

    def replay_case(self, case, overrides_dir, config_path, tag):
        is_copy = "improver-" in str(config_path)
        self.replay_calls.append((case.case_id, "copy" if is_copy else "accepted", tag))
        r = self.replay_pass(case, is_copy) if callable(self.replay_pass) else self.replay_pass
        if isinstance(r, BaseException):
            raise r
        return CaseOutcome(passed=r, detail="fake")


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    files = {"navigator/loop/overrides/README.md": "readme\n", "navigator/loop/gate.py": "G = 1\n",
             "navigator/config/C.yaml": (ROOT / "navigator/config/C.yaml").read_text()}
    for p, text in files.items():
        (r / p).parent.mkdir(parents=True, exist_ok=True)
        (r / p).write_text(text)
    yield r
    _unlock_tree(tmp_path)


@pytest.fixture(autouse=True)
def ready(tmp_path, monkeypatch):
    seed = tmp_path / "dev_seed"
    seed.mkdir()
    write_store(seed, '{"text": "dev lesson"}\n')
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", seed)
    monkeypatch.setattr(orchestrate, "load_key_papers", lambda t, allow_proposed=False: [{"key": "doi:10.1234/x"}])
    copies = dict(allowlist._COPIES)  # other test modules may leave their own registered copies
    yield
    assert allowlist._COPIES == copies  # every exit path cleans its improver copy


def go(deps, repo, tmp_path, approver=None, **kw):
    kw.setdefault("dry_run", False)
    if "topics" not in kw:
        kw.setdefault("_topics_override_for_tests", DEV1)
    kw.setdefault("rounds", 1)
    return run_loop(deps, approver=approver or ScriptedApprover([]), runs_dir=tmp_path / "runs", repo_root=repo, **kw)


def done_rows(tmp_path, sub=""):
    return [r for r in read_rounds(tmp_path / "runs" / sub) if r["step"] == "done"]


# ---------------- topics and preconditions ----------------

def test_loop_refuses_test_topics(tmp_path, repo):
    d = FakeDeps(tmp_path)
    for dry in (True, False):
        with pytest.raises(TopicNotAllowed):
            go(d, repo, tmp_path, topics=[SPLIT.test[0]], dry_run=dry)
    with pytest.raises(TopicNotAllowed):
        go(d, repo, tmp_path, topics=SPLIT.dev[:1], dry_run=True)  # dry mode: dry topics only
    assert d.eval_calls == [] and d.transport.calls == []


def test_loop_never_reads_split_test_key():
    for mod in ("orchestrate.py", "deps.py"):
        tree = ast.parse((ROOT / "navigator/loop" / mod).read_text())
        for n in ast.walk(tree):
            if isinstance(n, ast.Subscript):
                assert not (isinstance(n.slice, ast.Constant) and n.slice.value == "test"), mod
            if isinstance(n, ast.Attribute):
                assert n.attr != "test", f"{mod}: .test attribute"
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                assert "overfit" not in n.value, f"{mod} names the overfit log"


def _raise(e):
    def f(*a, **k):
        raise e
    return f


PRECONDITIONS = {
    "guards fail": (lambda d, mp, tmp: setattr(d, "guard_error", RuntimeError("leak")), RuntimeError),
    "judge not frozen": (lambda d, mp, tmp: setattr(d, "judge_error", JudgeNotFrozen("x")), JudgeNotFrozen),
    "split changed": (lambda d, mp, tmp: mp.setattr(orchestrate, "assert_split_frozen", _raise(SplitChanged("x"))),
                      SplitChanged),
    "topics changed": (lambda d, mp, tmp: mp.setattr(orchestrate, "assert_topics_frozen",
                                                     _raise(TopicsChanged("x"))), TopicsChanged),
    "key papers not reviewed": (lambda d, mp, tmp: mp.setattr(orchestrate, "load_key_papers",
                                                              _raise(KeyPapersNotReviewed("x"))), KeyPapersNotReviewed),
    "noise protocol mismatch": (lambda d, mp, tmp: setattr(d, "noise_error", NoiseProtocolMismatch("x")),
                                NoiseProtocolMismatch),
    "spend cap missing": (lambda d, mp, tmp: setattr(d, "spend", SpendTracker(Budgets(
        per_run_usd=1.0, per_round_usd=30.0, total_usd=math.inf))), SpendCapMissing),
    "improver llm not agent": (lambda d, mp, tmp: setattr(d, "llm", LLM(CFG.judge, tracker=d.spend,
                                                                         transport=d.transport)), ValueError),
    "rounds above 5": (lambda d, mp, tmp: None, ValueError),
    "rounds below 1": (lambda d, mp, tmp: None, ValueError),
}


@pytest.mark.parametrize("name", list(PRECONDITIONS))
def test_preconditions_fail_closed_each(name, tmp_path, repo, monkeypatch):
    d = FakeDeps(tmp_path)
    setup, exc = PRECONDITIONS[name]
    setup(d, monkeypatch, tmp_path)
    rounds = {"rounds above 5": 6, "rounds below 1": 0}.get(name, 1)
    with pytest.raises(exc):
        go(d, repo, tmp_path, rounds=rounds)
    assert d.eval_calls == [] and d.transport.calls == []  # nothing spent
    assert not (tmp_path / "runs" / "rounds.jsonl").exists()


def test_loop_runs_live_with_no_frozen_store(tmp_path, repo):  # D94: C is lessons-off like A
    for p in (tmp_path / "dev_seed").glob("*.json*"):
        p.unlink()
    d = FakeDeps(tmp_path)
    assert go(d, repo, tmp_path, ScriptedApprover(["veto"])).rounds_run == 1 and d.eval_calls


def test_guards_run_last_among_preconditions(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.noise_error = NoiseProtocolMismatch("x")
    with pytest.raises(NoiseProtocolMismatch):
        go(d, repo, tmp_path)
    assert "guards" not in d.events  # the guards spend LLM calls: only after every free check passed


# ---------------- dry run ----------------

def test_dry_run_uses_dry_topics_and_writes_under_dry_dir(tmp_path, repo):
    d = FakeDeps(tmp_path)
    res = run_loop(d, rounds=5, approver=ScriptedApprover(["veto"]), runs_dir=tmp_path / "runs", repo_root=repo)
    assert res.dry_run and res.rounds_run == 1
    ev = json.loads(next((tmp_path / "runs" / "dry" / "evals").glob("*/*/eval.json")).read_text())
    assert ev["topics"] == SPLIT.dry and ev["seeds"] == list(range(CFG.seeds))
    rows = done_rows(tmp_path, "dry")
    assert len(rows) == 1 and rows[0]["outcome"] == "dry"  # D50: dry topics reach the improver and the gate
    assert not (tmp_path / "runs" / "rounds.jsonl").exists()  # nothing outside dry/


def test_dry_run_never_writes_states_or_frozen_round_or_real_overrides(tmp_path, repo, monkeypatch):
    monkeypatch.setattr(orchestrate, "improver_view", lambda *a, **k: ImproverView("Run report\n"))
    d = FakeDeps(tmp_path, metrics={None: BASE, "Prefer specific gaps.\n": BETTER})
    approver = ScriptedApprover(["approve"])
    before = build_manifest(repo, [])
    res = run_loop(d, approver=approver, runs_dir=tmp_path / "runs", repo_root=repo)
    assert len(approver.asked) == 1  # the human is still asked in a dry run
    rows = done_rows(tmp_path, "dry")
    assert rows[0]["outcome"] == "dry" and rows[0]["would_keep"] is True
    assert build_manifest(repo, []) == before  # the real tree, overrides included, is untouched
    runs = tmp_path / "runs"
    assert not (runs / "states").exists() and not (runs / "dry" / "states").exists()
    assert not list(runs.rglob("frozen_round.json")) and res.frozen is None


# ---------------- one round ----------------

def test_round_keeps_change_when_all_checks_pass_and_human_approves(tmp_path, repo):
    d = FakeDeps(tmp_path)
    approver = ScriptedApprover(["approve"])
    res = go(d, repo, tmp_path, approver=approver)
    assert (repo / OVR).read_text() == "Prefer specific gaps.\n"
    st = json.loads((tmp_path / "runs/states/round-1/state.json").read_text())
    assert st["dev_metrics"]["mean_match"] == pytest.approx(6.37)
    assert (tmp_path / "runs/states/round-1/overrides/synthesis.md").exists()
    assert res.kept == [1] and res.frozen["round"] == 1
    assert "6.37" not in approver.asked[0] and "Rationale" in approver.asked[0]  # no scores to the human
    veto = [json.loads(x) for x in (tmp_path / "runs/vetoes.jsonl").read_text().splitlines()]
    assert [v["outcome"] for v in veto] == ["kept"]


def test_round_drops_when_gain_below_margin(tmp_path, repo):
    d = FakeDeps(tmp_path, metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT})
    before = build_manifest(repo, [])
    go(d, repo, tmp_path)
    assert build_manifest(repo, []) == before
    row = done_rows(tmp_path)[0]
    assert row["outcome"] == "dropped" and "main score did not rise beyond noise" in row["reasons"]


def test_round_drops_when_regression_case_fails(tmp_path, repo):
    # D49: a case blocks only if it passes under the accepted state and fails under the copy
    d = FakeDeps(tmp_path, failures=lambda i, r: (["doi:10.1234/x"], []), replay_pass=lambda c, copy: not copy)
    approver = ScriptedApprover([])
    go(d, repo, tmp_path, approver=approver)
    row = done_rows(tmp_path)[0]
    assert row["outcome"] == "dropped" and "regression tests failed" in row["reasons"]
    assert [k for _, k, _ in d.replay_calls] == ["accepted", "copy"]
    assert not (repo / OVR).exists() and approver.asked == []


def test_human_veto_logged_and_dropped(tmp_path, repo):
    d = FakeDeps(tmp_path)
    go(d, repo, tmp_path, approver=ScriptedApprover(["veto"]))
    veto = [json.loads(x) for x in (tmp_path / "runs/vetoes.jsonl").read_text().splitlines()]
    assert veto[0]["outcome"] == "vetoed" and veto[0]["human"] == "veto"
    assert not (repo / OVR).exists() and done_rows(tmp_path)[0]["outcome"] == "vetoed"


def test_human_not_asked_when_check_fails(tmp_path, repo):
    d = FakeDeps(tmp_path, metrics={None: BASE, "Prefer specific gaps.\n": {**BETTER, "false_gap_rate": 0.5}})
    approver = ScriptedApprover([])
    go(d, repo, tmp_path, approver=approver)
    assert approver.asked == [] and "false-gap rate got worse beyond noise" in done_rows(tmp_path)[0]["reasons"]


def test_budget_exceeded_stops_cleanly_and_cleans_copy(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = lambda ov, cp: (_ for _ in ()).throw(BudgetExceeded("total")) if "improver-" in str(cp) else None
    before = build_manifest(repo, [])
    res = go(d, repo, tmp_path, rounds=3)
    assert res.stop_reason == "budget" and res.stop_scope == "total" and build_manifest(repo, []) == before
    rows = read_rounds(tmp_path / "runs")
    assert any(r["step"] == "stopped" and r["reason"] == "budget" and r["round"] == 1 for r in rows)
    assert res.frozen is None and not (tmp_path / "runs/frozen_round.json").exists()  # D51: never auto-freezes
    assert len(d.transport.calls) == 1  # stopped in round 1, nothing more spent


@pytest.mark.parametrize("path", ["success", "drop", "exception"])
def test_copy_cleaned_up_on_every_exit_path(path, tmp_path, repo, monkeypatch):
    made = []
    real = orchestrate.apply_diff

    def spy(diff, workdir, *a, **k):
        out = real(diff, workdir, *a, **k)
        made.append(Path(str(out[0])[:-len(OVR)]))
        return out
    monkeypatch.setattr(orchestrate, "apply_diff", spy)
    d = FakeDeps(tmp_path, metrics=None if path != "drop" else {None: BASE})
    if path == "exception":
        d.on_evaluate = lambda ov, cp: (_ for _ in ()).throw(RuntimeError("boom")) if "improver-" in str(cp) else None
        with pytest.raises(RuntimeError, match="boom"):
            go(d, repo, tmp_path)
    else:
        go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert made and not made[0].exists()


# ---------------- what the improver sees ----------------

def test_improver_view_only_input_to_improver(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=lambda i, r: (["doi:10.1234/x"], []))
    go(d, repo, tmp_path, approver=ScriptedApprover(["veto"]))
    (user,) = d.transport.calls
    assert "Run report for topic" in user and "doi:10.1234/x" in user
    for bad in ("5.37", "mean_match", "gain", "margin", "noise", *SPLIT.test, "overfit"):
        assert bad not in user, bad


def test_prior_rejected_fixed_vocabulary_only(tmp_path, repo, monkeypatch):
    seen = []
    real = orchestrate.propose_change

    def spy(view, llm, **kw):
        seen.append(list(kw["prior_rejected"] or []))
        return real(view, llm, **kw)
    monkeypatch.setattr(orchestrate, "propose_change", spy)
    d = FakeDeps(tmp_path, replies=[reply(BAD_DIFF), "no diff here", reply(NEW_DIFF)],
                 metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT})
    go(d, repo, tmp_path, rounds=4)
    assert seen[0] == [] and seen[1] and all(r in FIXED_REASONS for s in seen for r in s)
    assert all(not re.search(r"\d", r) for s in seen for r in s)
    assert "main score did not rise beyond noise" in seen[3]


def test_proposal_parse_error_skips_round_not_crash(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=["I would change things."])
    go(d, repo, tmp_path)
    row = done_rows(tmp_path)[0]
    assert row["outcome"] == "skipped" and row["reasons"] == ["proposal unusable"]
    assert len(d.eval_calls) == 1  # baseline only


def test_view_leak_skips_round_not_crash(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=lambda i, r: ([], [(1, "gap about GPT-3.5 scaling", None)]))
    go(d, repo, tmp_path)
    assert done_rows(tmp_path)[0]["reasons"] == ["proposal unusable"] and d.transport.calls == []


def test_disallowed_change_recorded_and_continues(tmp_path, repo):
    # a failure in every baseline, so round 2 has regression cases (an empty suite fails after round one)
    d = FakeDeps(tmp_path, replies=[reply(BAD_DIFF), reply(NEW_DIFF)], failures=lambda i, r: (["doi:10.1234/x"], []))
    go(d, repo, tmp_path, rounds=2, approver=ScriptedApprover(["approve"]))
    rows = done_rows(tmp_path)
    assert rows[0]["outcome"] == "rejected" and rows[0]["reasons"] == ["change outside the allowed files"]
    assert rows[1]["outcome"] == "kept" and (repo / "navigator/loop/gate.py").read_text() == "G = 1\n"


# ---------------- manifest ----------------

def test_manifest_verified_before_and_after_eval(tmp_path, repo, monkeypatch):
    d = FakeDeps(tmp_path)
    real = orchestrate.verify_unchanged_outside_allowlist
    monkeypatch.setattr(orchestrate, "verify_unchanged_outside_allowlist",
                        lambda root, m, *a: (d.events.append(("verify", Path(root))), real(root, m, *a))[1])
    go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    i = next(i for i, e in enumerate(d.events) if e[0] == "evaluate" and "improver-" in str(e[1]))
    assert any(e[0] == "verify" for e in d.events[:i]) and any(e[0] == "verify" for e in d.events[i + 1:])


def test_protected_file_changed_during_eval_raises_and_aborts_round(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=[reply(NEW_DIFF)])

    def tamper(ov, cp):
        if "improver-" in str(cp):
            (cp.parents[1] / "loop" / "gate.py").write_text("G = 666\n")
    d.on_evaluate = tamper
    with pytest.raises(ProtectedFileChanged):
        go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert not (repo / OVR).exists() and not (tmp_path / "runs/states/round-1").exists()
    assert not (tmp_path / "runs/frozen_round.json").exists()


def test_kept_change_copies_only_allowlisted_files(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = lambda ov, cp: (cp.parents[2] / "stray.txt").write_text("x") if "improver-" in str(cp) else None
    before = build_manifest(repo)
    with pytest.raises(ProtectedFileChanged):  # a stray file in the copy is caught, never copied
        go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert build_manifest(repo) == before and not (repo / OVR).exists()
    d2 = FakeDeps(tmp_path)
    go(d2, repo, tmp_path / "second", approver=ScriptedApprover(["approve"]))
    allowlist.verify_unchanged_outside_allowlist(repo, before)  # only allowlisted files changed
    assert (repo / OVR).exists() and not (repo / "stray.txt").exists()


# ---------------- state, resume, frozen ----------------

def test_resume_skips_completed_evaluations_no_respend(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=[reply(NEW_DIFF), RuntimeError("crash")],
                 metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT})
    with pytest.raises(RuntimeError, match="crash"):
        go(d, repo, tmp_path, rounds=2)
    assert len(d.eval_calls) == 2 and len(d.transport.calls) == 2  # baseline + round-1 copy; round 2 crashed
    d2 = FakeDeps(tmp_path, replies=[reply(NEW_DIFF)], metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT})
    go(d2, repo, tmp_path, rounds=2)
    assert d2.eval_calls == [] and len(d2.transport.calls) == 1  # round 1 not re-run, evaluations reused
    assert [r["round"] for r in done_rows(tmp_path)] == [1, 2]


def test_completed_loop_refuses_rerun(tmp_path, repo):
    go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert (tmp_path / "runs/frozen_round.json").exists()
    d = FakeDeps(tmp_path)
    with pytest.raises(LoopAlreadyFrozen):
        go(d, repo, tmp_path)
    assert d.eval_calls == []


def test_rounds_jsonl_contains_scoring_details_but_improver_input_does_not(tmp_path, repo):
    d = FakeDeps(tmp_path, metrics={None: BASE, "Prefer specific gaps.\n": SLIGHT})
    go(d, repo, tmp_path, rounds=2)
    rows = done_rows(tmp_path)
    r = rows[0]
    assert r["gain"] == pytest.approx(0.1) and r["margin"] == pytest.approx(0.2)
    assert r["before"]["mean_match"] == pytest.approx(5.37) and r["se"]["mean_match"] == 0.1
    assert set(r["checks"]) >= {"main_gain", "regression"} and "spend" in r
    for user in d.transport.calls:
        assert "5.37" not in user and "0.2" not in user and "gain" not in user


def test_suite_accumulates_cases_across_rounds_and_dedups(tmp_path, repo):
    keys = {0: ["doi:10.1234/a"], 1: ["doi:10.1234/a", "doi:10.1234/b"]}
    d = FakeDeps(tmp_path, failures=lambda i, r: (keys.get(i, keys[1]), []), replay_pass=lambda c, copy: not copy)
    go(d, repo, tmp_path, rounds=2)
    assert len(list((tmp_path / "runs/suite/cases").glob("*.json"))) == 2
    kinds = Counter(k for _, k, _ in d.replay_calls)
    # round 1: one case under both states; round 2 (same accepted state): the old case's accepted replay is
    # cached, so only the new one is replayed under the accepted state, and both under the copy
    assert kinds == {"accepted": 2, "copy": 3}


def test_empty_suite_only_allowed_round_one(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=[reply(NEW_DIFF), reply(EDIT_DIFF)],
                 metrics={None: BASE, "Prefer specific gaps.\n": BETTER,
                          "Prefer very specific gaps.\n": {**BETTER, "mean_match": 7.37}})
    go(d, repo, tmp_path, rounds=2, approver=ScriptedApprover(["approve"]))
    rows = done_rows(tmp_path)
    assert rows[0]["outcome"] == "kept" and "no regression cases yet" in rows[0]["reasons"]
    assert rows[1]["outcome"] == "dropped" and "regression suite is empty after round one" in rows[1]["reasons"]


def test_no_overfit_jsonl_written(tmp_path, repo):
    go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert not list(tmp_path.rglob("*overfit*"))


# ---------------- CLI ----------------

def test_cli_refuses_without_cap_and_confirm_live(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(cli, "_start", lambda *a, **k: called.append(a) or 0)
    assert cli.main(["--run", "--cap-usd", "5"]) == 2  # no --confirm-live
    assert cli.main(["--run", "--confirm-live"]) == 2  # no cap
    assert cli.main(["--run", "--confirm-live", "--cap-usd", "inf"]) == 2
    assert cli.main(["--run", "--confirm-live", "--cap-usd", "0"]) == 2
    assert cli.main(["--dry-run"]) == 2  # a dry run spends too: cap required
    assert called == []
    assert cli.main(["--run", "--confirm-live", "--cap-usd", "5", "--rounds", "3"]) == 0
    assert cli.main(["--cap-usd", "2"]) == 0
    assert [(c[1], c[2], c[3]) for c in called] == [(False, 5.0, 3), (True, 2.0, 1)]


# ================= Task 16b fix round =================

from navigator.config.loader import LoopConfig  # noqa: E402
from navigator.loop.deps import RealDeps  # noqa: E402
from navigator.loop.orchestrate import ProtocolChanged, finish_loop  # noqa: E402
from navigator.loop.state import load_frozen_state  # noqa: E402
from navigator.topics.loader import TopicNotAllowed as TNA, allowed_topic_set  # noqa: E402

GAPFAIL = lambda i, r: ([], [(1, "gap one", None)])  # noqa: E731


def _boom_on_copy(exc):
    return lambda ov, cp: (_ for _ in ()).throw(exc) if "improver-" in str(cp) else None


# ---- I-1 ----

def _real_deps(tmp_path, dry):
    sp = load_split()
    return RealDeps(CFG, tmp_path / "loop", dry_run=dry, topics=sp.dry if dry else sp.dev, agent=None,
                    judge_llm=None, past_search=None, future_pool=None, noise_path=tmp_path / "noise.json")


def test_real_deps_dry_run_path_with_dry_topics_without_key_papers(tmp_path):
    d = _real_deps(tmp_path, dry=True)
    t = SPLIT.dry[0]
    d.check_inputs([t])  # no key papers for a dry topic: warned, not raised
    rd = make_run(tmp_path / "r", t, 0)
    ev = EvalResult(state_hash="h", topics=[t], seeds=[0], runs=[RunEval(
        topic=t, seed=0, run_dir=str(rd), n_gaps=2, metrics=BASE, gaps=[Gap(text="gap one", rank=1),
                                                                         Gap(text="gap two", rank=2)],
        false_gap_flags=[True, False], specific_flags=[True, False])])
    (f,) = d.stage_failures(ev)
    assert f.stage_scores.screening_recall is None and f.missed_keys == []
    assert f.false_gaps == [(1, "gap one", None)] and f.generic_gaps == ["gap two"]
    view = orchestrate._build_view([f], allowed_topic_set(True))
    assert f"topic {t}" in view
    n = orchestrate._add_cases([f], tmp_path / "suite", CFG, allowed_topic_set(True))
    checks = sorted(json.loads(p.read_text())["check"] for p in (tmp_path / "suite/cases").glob("*.json"))
    assert n == 2 and checks == ["gap_not_already_addressed", "gap_specific"]  # no key_paper_kept case


def test_live_run_missing_key_papers_raises_before_any_spend(tmp_path, repo, monkeypatch):
    import navigator.topics.loader as loader
    d = FakeDeps(tmp_path)
    d.input_error = KeyError(SPLIT.dev[0])
    with pytest.raises(KeyError):
        go(d, repo, tmp_path)
    assert d.eval_calls == [] and d.transport.calls == [] and "guards" not in d.events
    real = _real_deps(tmp_path, dry=False)
    monkeypatch.setattr(loader, "load_key_papers", _raise(KeyError(SPLIT.dev[0])))
    with pytest.raises(KeyError):  # live: a missing key-papers entry raises
        real.check_inputs(SPLIT.dev[:1])


def test_dry_run_reaches_apply_replay_gate_with_fakes(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=GAPFAIL)
    approver = ScriptedApprover(["approve"])
    run_loop(d, approver=approver, runs_dir=tmp_path / "runs", repo_root=repo)
    row = done_rows(tmp_path, "dry")[0]
    assert row["outcome"] == "dry" and row["would_keep"] is True and len(approver.asked) == 1
    assert {k for _, k, _ in d.replay_calls} == {"accepted", "copy"} and row["cases"]
    assert not (repo / OVR).exists()


def test_evaluate_refuses_disallowed_topic_before_spend(tmp_path, monkeypatch):
    import navigator.systems.arc_runner as ar
    monkeypatch.setattr(ar, "run_phase1", _raise(AssertionError("spent")))
    with pytest.raises(TNA):
        RealDeps(CFG, tmp_path, dry_run=False, topics=[SPLIT.test[0]], agent=None, judge_llm=None,
                 past_search=None, future_pool=None, noise_path=tmp_path / "n")
    d = _real_deps(tmp_path, dry=False)
    for bad in ([SPLIT.test[0]], [SPLIT.dry[0]]):
        with pytest.raises(TNA):
            d.evaluate(tmp_path, tmp_path / "C.yaml", bad, [0], "t")
        with pytest.raises(TNA):
            d.check_inputs(bad)
    case = orchestrate.RegressionCase(case_id="c", topic_id=SPLIT.test[0], stage=5, check="key_paper_kept",
                                      target="doi:10.1234/x", stage_input_path="i", created_from_run="r")
    with pytest.raises(TNA):
        d.replay_case(case, tmp_path, tmp_path / "C.yaml", "t")


# ---- I-2 ----

def test_orchestrator_persists_leak_event_and_aborts(tmp_path, repo):
    from navigator.systems.arc_runner import LeakRisk
    d = FakeDeps(tmp_path, failures=GAPFAIL, replay_pass=lambda c, copy: LeakRisk("candidate x") if copy else True)
    with pytest.raises(LeakRisk):
        go(d, repo, tmp_path)
    ev = [json.loads(x) for x in (tmp_path / "runs/leak_events.jsonl").read_text().splitlines()]
    assert ev[0]["round"] == 1 and ev[0]["error"] == "LeakRisk"
    assert not done_rows(tmp_path) and not (tmp_path / "runs/frozen_round.json").exists()


def test_budget_in_replay_stops_loop_not_a_failed_case(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=GAPFAIL,
                 replay_pass=lambda c, copy: BudgetExceeded("per_round cap hit: x") if copy else True)
    res = go(d, repo, tmp_path)
    assert res.stop_reason == "budget" and res.stop_scope == "per_round" and not done_rows(tmp_path)
    assert len(d.eval_calls) == 1  # no paid after-evaluation of a doomed round


# ---- I-3 ----

def test_protocol_json_written_once(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=[RuntimeError("crash")])
    with pytest.raises(RuntimeError):
        go(d, repo, tmp_path)
    p = tmp_path / "runs/protocol.json"
    first = p.read_text()
    proto = json.loads(first)
    assert proto["judge_prompt_sha256"] == "j" and proto["seeds_per_evaluation"] == CFG.seeds
    assert proto["topics"] == DEV1 and proto["gate_k"] == CFG.loop.gate_k and proto["rounds_cap"] == 5
    assert proto["agent"]["model"] == CFG.agent.model and proto["judge"]["model"] == CFG.judge.model
    go(FakeDeps(tmp_path, metrics={None: BASE}), repo, tmp_path)
    assert p.read_text() == first


def test_resume_refuses_when_protocol_differs(tmp_path, repo):
    with pytest.raises(RuntimeError):
        go(FakeDeps(tmp_path, replies=[RuntimeError("crash")]), repo, tmp_path)
    d = FakeDeps(tmp_path)
    d.proto["frozen_json_sha256"] = "other"
    with pytest.raises(ProtocolChanged, match="frozen_json_sha256"):
        go(d, repo, tmp_path)
    assert d.eval_calls == []


def test_eval_cache_not_reused_after_judge_prompt_change(tmp_path, repo):
    d1 = FakeDeps(tmp_path, replies=[RuntimeError("crash")])
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path)
    (tmp_path / "runs/protocol.json").unlink()  # even with the record gone, caches are keyed by the protocol
    d2 = FakeDeps(tmp_path, replies=[RuntimeError("crash")])
    d2.proto["judge_prompt_sha256"] = "changed"
    with pytest.raises(RuntimeError):
        go(d2, repo, tmp_path)
    assert len(d2.eval_calls) == 1 and d2.eval_calls[0].split("/")[0] != d1.eval_calls[0].split("/")[0]


# ---- I-4 ----

def test_case_failing_in_accepted_state_does_not_block(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=GAPFAIL, replay_pass=False)  # a known failure, not a regression
    go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert done_rows(tmp_path)[0]["outcome"] == "kept"
    assert [k for _, k, _ in d.replay_calls] == ["accepted"]  # the copy is not replayed for a known failure


def test_replay_error_drops_round_with_fixed_reason(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=GAPFAIL, replay_pass=lambda c, copy: TimeoutError("x") if copy else True)
    approver = ScriptedApprover([])
    go(d, repo, tmp_path, approver=approver)
    row = done_rows(tmp_path)[0]
    assert row["outcome"] == "dropped" and row["reasons"] == ["regression replay unavailable"]
    assert "regression replay unavailable" in FIXED_REASONS and approver.asked == []
    assert len(d.eval_calls) == 1  # no after-evaluation once the suite is unavailable
    assert not (tmp_path / "runs/vetoes.jsonl").exists()


def test_per_case_results_logged_in_rounds_jsonl(tmp_path, repo):
    d = FakeDeps(tmp_path, failures=GAPFAIL, replay_pass=lambda c, copy: not copy)
    go(d, repo, tmp_path)
    (case,) = done_rows(tmp_path)[0]["cases"]
    assert case["check"] == "gap_not_already_addressed" and case["accepted"] == "pass" and case["copy"] == "fail"
    assert set(case) == {"case_id", "check", "accepted", "copy", "error"}


def _capped(tmp_path, new, total):
    d = FakeDeps(tmp_path, metrics={None: BASE},  # no gain: every round drops, the suite keeps growing
                 failures=lambda i, r: (["doi:10.1234/a", "doi:10.1234/b", "doi:10.1234/c"],
                                        [(1, "gap one", None)]))
    d.cfg = CFG.model_copy(update={"loop": LoopConfig(max_new_cases_per_round=new, max_suite_cases=total)})
    return d


def _targets(tmp_path):
    return sorted(json.loads(p.read_text())["target"] for p in (tmp_path / "runs/suite/cases").glob("*.json"))


def test_new_cases_per_round_capped_deterministically(tmp_path, repo):
    go(_capped(tmp_path, 2, 40), repo, tmp_path)
    assert _targets(tmp_path) == ["doi:10.1234/a", "doi:10.1234/b"]  # stage 5 first, then rank


def test_total_suite_size_capped(tmp_path, repo):
    go(_capped(tmp_path, 2, 3), repo, tmp_path, rounds=3)
    assert _targets(tmp_path) == ["doi:10.1234/a", "doi:10.1234/b", "doi:10.1234/c"]


def test_accepted_state_replay_cached_per_state_hash(tmp_path, repo):
    d = FakeDeps(tmp_path, metrics={None: BASE}, failures=GAPFAIL)
    go(d, repo, tmp_path, rounds=2)
    kinds = [(k, tag) for _, k, tag in d.replay_calls]
    acc = [t for k, t in kinds if k == "accepted"]
    assert len(acc) == 1 and len([k for k, _ in kinds if k == "copy"]) == 2  # same accepted state: cached
    assert acc[0].split("/")[1] == done_rows(tmp_path)[0]["before_state"]


# ---- I-5 ----

def test_budget_stop_does_not_freeze_and_is_resumable(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = _boom_on_copy(BudgetExceeded("per_run cap hit: spent"))
    res = go(d, repo, tmp_path)
    assert res.stop_scope == "per_run" and res.frozen is None
    d2 = FakeDeps(tmp_path, replies=["unused"])
    res2 = go(d2, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert res2.frozen["round"] == 1 and d2.transport.calls == []  # stored proposal reused
    assert len(d2.eval_calls) == 1  # only the copy evaluation that was cut off


def test_budget_stop_in_baseline_is_resumable(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = lambda ov, cp: (_ for _ in ()).throw(BudgetExceeded("total cap hit: x"))
    res = go(d, repo, tmp_path)
    assert res.stop_scope == "total" and res.frozen is None and not (tmp_path / "runs/states").exists()
    res2 = go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert res2.frozen is not None and res2.kept == [1]


def test_finish_flag_freezes_best_state_so_far_and_refuses_rerun(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = _boom_on_copy(BudgetExceeded("per_round cap hit: x"))
    go(d, repo, tmp_path, rounds=3)
    rec = finish_loop(tmp_path / "runs")
    assert rec["round"] == 0 and load_frozen_state(tmp_path / "runs").round == 0
    with pytest.raises(LoopAlreadyFrozen):
        finish_loop(tmp_path / "runs")
    with pytest.raises(LoopAlreadyFrozen):
        go(FakeDeps(tmp_path), repo, tmp_path)


def test_finish_requires_confirm_live(monkeypatch):
    called = []
    monkeypatch.setattr(cli, "finish_loop", lambda runs_dir, **k: called.append(runs_dir) or {"round": 0})
    assert cli.main(["--finish"]) == 2 and called == []
    assert cli.main(["--finish", "--confirm-live"]) == 0 and called == [cli.RUNS_DIR]


def test_per_run_cap_trip_message_names_scope(tmp_path, repo):
    d = FakeDeps(tmp_path)
    d.on_evaluate = _boom_on_copy(BudgetExceeded("per_run cap hit: spent 1.0 of 1.0 USD"))
    msg = cli.stop_message(go(d, repo, tmp_path))
    assert "per_run" in msg and "--finish" in msg and "raise" in msg


# ---- folded-in ----

def test_live_run_uses_full_dev_list(tmp_path, repo):
    d = FakeDeps(tmp_path, replies=[RuntimeError("stop here")])
    with pytest.raises(RuntimeError):
        run_loop(d, dry_run=False, rounds=1, approver=ScriptedApprover([]), runs_dir=tmp_path / "runs",
                 repo_root=repo)
    assert json.loads((tmp_path / "runs/protocol.json").read_text())["topics"] == SPLIT.dev
    with pytest.raises(TopicNotAllowed):  # a live run cannot take a dev subset
        run_loop(d, dry_run=False, topics=DEV1, approver=ScriptedApprover([]), runs_dir=tmp_path / "x",
                 repo_root=repo)


def test_human_answer_stored_before_logging_and_not_asked_twice_after_crash(tmp_path, repo, monkeypatch):
    real = orchestrate.log_decision
    monkeypatch.setattr(orchestrate, "log_decision", _raise(RuntimeError("crash in log")))
    with pytest.raises(RuntimeError):
        go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["veto"]))
    assert [r["answer"] for r in read_rounds(tmp_path / "runs") if r["step"] == "human"] == ["veto"]
    monkeypatch.setattr(orchestrate, "log_decision", real)
    approver = ScriptedApprover([])  # would raise if asked
    go(FakeDeps(tmp_path), repo, tmp_path, approver=approver)
    assert approver.asked == [] and done_rows(tmp_path)[0]["outcome"] == "vetoed"
    assert len((tmp_path / "runs/vetoes.jsonl").read_text().splitlines()) == 1


def test_total_cap_holds_across_resume(tmp_path, repo):
    d1 = FakeDeps(tmp_path, replies=[reply(NEW_DIFF), RuntimeError("crash")], metrics={None: BASE})
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path, rounds=2)
    spent = json.loads((tmp_path / "runs/spend.json").read_text())["total_usd"]
    assert spent == pytest.approx(d1.spend.total) and spent > 0
    d2 = FakeDeps(tmp_path, metrics={None: BASE}, budgets=Budgets(per_run_usd=spent / 2, per_round_usd=spent / 2,
                                                                  total_usd=spent / 2))
    res = go(d2, repo, tmp_path, rounds=2)
    assert res.stop_scope == "total" and d2.spend.total >= spent and d2.transport.calls == []


def test_copy_changed_refuses_symlink_source(tmp_path, repo):
    copy = tmp_path / "cp"
    (copy / "navigator/loop/overrides").mkdir(parents=True)
    (tmp_path / "secret.txt").write_text("outside\n")
    (copy / OVR).symlink_to(tmp_path / "secret.txt")
    with pytest.raises(allowlist.DisallowedChange, match="symlink"):
        orchestrate._copy_changed([copy / OVR], copy, repo)
    assert not (repo / OVR).exists()


def test_copy_changed_rechecks_yaml_bounds(tmp_path, repo):
    copy = tmp_path / "cp"
    (copy / "navigator/config").mkdir(parents=True)
    text = (repo / "navigator/config/C.yaml").read_text()
    (copy / "navigator/config/C.yaml").write_text(text.replace("quality_threshold: 4.0", "quality_threshold: 9.5"))
    with pytest.raises(allowlist.DisallowedChange, match="bounds"):
        orchestrate._copy_changed([copy / "navigator/config/C.yaml"], copy, repo)
    assert (repo / "navigator/config/C.yaml").read_text() == text


# ================= Task 16b re-review =================

def test_noise_config_hash_ignores_budgets(tmp_path):
    import yaml as _y
    from navigator.loop.deps import noise_meta
    base = ROOT / "navigator/config/base.yaml"
    d = _y.safe_load(base.read_text())
    d["budgets"]["per_run_usd"] = 7.0
    d["budgets"]["total_usd"] = 700.0
    other = tmp_path / "base.yaml"
    other.write_text(_y.safe_dump(d))
    judge = ROOT / "navigator/scoring/judge_prompt.txt"
    assert noise_meta(CFG, SPLIT.dev, base, judge) == noise_meta(CFG, SPLIT.dev, other, judge)
    d["seeds"] = 5
    other.write_text(_y.safe_dump(d))
    assert noise_meta(CFG, SPLIT.dev, base, judge)["config_hash"] != noise_meta(CFG, SPLIT.dev, other, judge)["config_hash"]


def test_real_deps_protocol_ignores_rate_limits_in_model_specs(tmp_path, repo):
    d = FakeDeps(tmp_path)
    go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    proto = json.loads((tmp_path / "runs/protocol.json").read_text())
    assert not {"tpm", "tpd", "rpm"} & set(proto["agent"]) and proto["agent"]["model"] == CFG.agent.model


class PerRunCapDeps(FakeDeps):
    """The copy evaluation's ARC run already spent `spent` USD (its checkpoint): like run_phase1 on resume, it
    raises per_run EVERY time that spend reaches the cap, not just once."""

    def __init__(self, *a, spent=1.0, **k):
        super().__init__(*a, **k)
        self.spent = spent

    def evaluate(self, overrides_dir, config_path, topics, seeds, tag):
        if "improver-" in str(config_path) and self.spent >= self.spend.budgets.per_run_usd:
            raise BudgetExceeded(f"per_run cap hit: spent {self.spent:.4f} of {self.spend.budgets.per_run_usd} USD")
        return super().evaluate(overrides_dir, config_path, topics, seeds, tag)


def _cli_env(monkeypatch, tmp_path, repo, approver_answers):
    made = []

    def make(cfg, loop_dir, dry_run, topics):
        d = PerRunCapDeps(tmp_path, budgets=cfg.budgets)
        made.append(d)
        return d
    monkeypatch.setattr(cli, "_make_deps", make)
    monkeypatch.setattr(cli, "REPO_ROOT", repo)
    monkeypatch.setattr(cli, "_approver", lambda: ScriptedApprover(list(approver_answers)))
    return made


def test_per_run_stop_then_cap_raise_then_resume_completes(tmp_path, repo, monkeypatch, capsys):
    made = _cli_env(monkeypatch, tmp_path, repo, ["approve"])
    base = ["--run", "--confirm-live", "--rounds", "1", "--runs-dir", str(tmp_path / "runs"), "--total-cap", "100"]
    assert cli.main(base) == 3
    assert "per_run" in capsys.readouterr().err
    assert cli.main(base) == 3  # same cap: the resumed run trips again
    assert cli.main(base + ["--per-run-cap", "2"]) == 0  # raised for this invocation only: completes
    assert (tmp_path / "runs/frozen_round.json").exists() and (repo / OVR).exists()
    assert [d.spend.budgets.per_run_usd for d in made] == [CFG.budgets.per_run_usd] * 2 + [2.0]


def test_cli_cap_overrides_apply_for_this_invocation_only(monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "_start", lambda *a, **k: seen.append(k["budgets"]) or 0)
    before = (ROOT / "navigator/config/base.yaml").read_bytes()
    assert cli.main(["--run", "--confirm-live", "--total-cap", "100", "--per-run-cap", "5",
                     "--per-round-cap", "40"]) == 0
    assert cli.main(["--run", "--confirm-live", "--total-cap", "100"]) == 0
    assert (seen[0].per_run_usd, seen[0].per_round_usd, seen[0].total_usd) == (5.0, 40.0, 100.0)
    assert (seen[1].per_run_usd, seen[1].per_round_usd) == (CFG.budgets.per_run_usd, CFG.budgets.per_round_usd)
    assert (ROOT / "navigator/config/base.yaml").read_bytes() == before  # no file is edited


def test_cli_cap_overrides_validated_ordering(monkeypatch, capsys):
    called = []
    monkeypatch.setattr(cli, "_start", lambda *a, **k: called.append(a) or 0)
    live = ["--run", "--confirm-live"]
    for bad in (["--total-cap", "100", "--per-run-cap", "50", "--per-round-cap", "10"],
                ["--total-cap", "10", "--per-run-cap", "20"], ["--total-cap", "100", "--per-run-cap", "inf"],
                ["--total-cap", "100", "--per-round-cap", "0"], ["--total-cap", "nan"], ["--per-run-cap", "1"]):
        assert cli.main(live + bad) == 2, bad
    assert called == []


# ---- N-2: loop lock ----

def _hold_lock(runs, pid):
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "loop.lock").write_text(json.dumps({"pid": pid, "started": "t"}))


def _dead_pid():
    import subprocess
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_second_loop_refused_while_lock_held(tmp_path, repo):
    import os
    from navigator.loop.state import LoopLocked
    _hold_lock(tmp_path / "runs", os.getpid())
    d = FakeDeps(tmp_path)
    with pytest.raises(LoopLocked, match=str(os.getpid())):
        go(d, repo, tmp_path)
    assert d.eval_calls == [] and (tmp_path / "runs/loop.lock").exists()  # someone else's lock is left alone


def test_finish_refused_while_loop_lock_held(tmp_path, repo):
    import os
    from navigator.loop.state import LoopLocked
    d = FakeDeps(tmp_path)
    d.on_evaluate = _boom_on_copy(BudgetExceeded("per_round cap hit: x"))
    go(d, repo, tmp_path)
    _hold_lock(tmp_path / "runs", os.getpid())
    with pytest.raises(LoopLocked):
        finish_loop(tmp_path / "runs")
    assert not (tmp_path / "runs/frozen_round.json").exists()


def test_stale_lock_requires_break_lock(tmp_path, repo):
    from navigator.loop.state import LoopLocked
    pid = _dead_pid()
    _hold_lock(tmp_path / "runs", pid)
    with pytest.raises(LoopLocked, match="break-lock"):
        go(FakeDeps(tmp_path), repo, tmp_path)
    res = go(FakeDeps(tmp_path), repo, tmp_path, approver=ScriptedApprover(["approve"]), break_lock=True)
    assert res.frozen is not None and not (tmp_path / "runs/loop.lock").exists()


def test_lock_released_on_exception(tmp_path, repo):
    with pytest.raises(RuntimeError):
        go(FakeDeps(tmp_path, replies=[RuntimeError("crash")]), repo, tmp_path)
    assert not (tmp_path / "runs/loop.lock").exists()
    with pytest.raises(LoopAlreadyFrozen):  # finish takes and releases the lock too
        finish_loop(tmp_path / "runs") and finish_loop(tmp_path / "runs")
    assert not (tmp_path / "runs/loop.lock").exists()


# ---- N-3: atomic writes and torn files ----

def test_torn_accepted_replay_recomputed(tmp_path, repo):
    d1 = FakeDeps(tmp_path, replies=[reply(NEW_DIFF), RuntimeError("crash")], metrics={None: BASE}, failures=GAPFAIL)
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path, rounds=2)
    files = list((tmp_path / "runs/evals").rglob("accepted_replays/*.json"))
    assert files
    for f in files:
        f.write_text('{"passed": tr')
    d2 = FakeDeps(tmp_path, metrics={None: BASE}, failures=GAPFAIL)
    go(d2, repo, tmp_path, rounds=2)
    assert [k for _, k, _ in d2.replay_calls].count("accepted") == len(files)
    assert done_rows(tmp_path)[-1]["round"] == 2


def test_torn_proposal_reproposed(tmp_path, repo):
    d1 = FakeDeps(tmp_path)
    d1.on_evaluate = _boom_on_copy(RuntimeError("crash in copy eval"))
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path)
    (tmp_path / "runs/proposals/round-1.json").write_text('{"diff": "--- a')
    d2 = FakeDeps(tmp_path)
    go(d2, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert len(d2.transport.calls) == 1 and done_rows(tmp_path)[0]["outcome"] == "kept"


def test_torn_protocol_json_raises_clear_error(tmp_path, repo):
    from navigator.loop.state import ProtocolFileCorrupt
    with pytest.raises(RuntimeError):
        go(FakeDeps(tmp_path, replies=[RuntimeError("crash")]), repo, tmp_path)
    (tmp_path / "runs/protocol.json").write_text('{"topics": [')
    d = FakeDeps(tmp_path)
    with pytest.raises(ProtocolFileCorrupt, match="protocol.json"):
        go(d, repo, tmp_path)
    assert d.eval_calls == []


def test_protocol_written_atomically(tmp_path, repo, monkeypatch):
    import os
    real = os.replace

    def fail_protocol(src, dst, *a, **k):
        if Path(dst).name == "protocol.json":
            raise OSError("disk gone")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(os, "replace", fail_protocol)
    with pytest.raises(OSError, match="disk gone"):
        go(FakeDeps(tmp_path), repo, tmp_path)
    assert not (tmp_path / "runs/protocol.json").exists()  # never a half-written protocol record


# ---- N-4, N-6 ----

def test_refused_resume_spends_nothing(tmp_path, repo):
    with pytest.raises(RuntimeError):
        go(FakeDeps(tmp_path, replies=[RuntimeError("crash")]), repo, tmp_path)
    d = FakeDeps(tmp_path)
    d.proto["judge_prompt_sha256"] = "changed"
    with pytest.raises(ProtocolChanged):
        go(d, repo, tmp_path)
    assert "guards" not in d.events and d.spend.total == pytest.approx(
        json.loads((tmp_path / "runs/spend.json").read_text())["total_usd"])


def test_resume_at_total_cap_exits_cleanly_with_stopped_row(tmp_path, repo):
    d1 = FakeDeps(tmp_path, replies=[reply(NEW_DIFF), RuntimeError("crash")], metrics={None: BASE})
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path, rounds=2)
    spent = json.loads((tmp_path / "runs/spend.json").read_text())["total_usd"]
    d2 = FakeDeps(tmp_path, budgets=Budgets(per_run_usd=spent, per_round_usd=spent, total_usd=spent))
    res = go(d2, repo, tmp_path, rounds=2)  # the guards' first check trips the total cap
    assert res.stop_scope == "total" and "guards" in d2.events and d2.eval_calls == []
    assert read_rounds(tmp_path / "runs")[-1]["step"] == "stopped"
    assert "total" in cli.stop_message(res) and "--total-cap" in cli.stop_message(res)


# ================= Task 21 Group A =================

def test_A1_loop_checks_noise_against_start_agent_state(tmp_path, repo):
    from navigator.loop.deps import agent_state_meta
    d = FakeDeps(tmp_path)
    want = agent_state_meta(tmp_path / "runs", repo)  # before the loop: the real tree, no round-0 yet
    go(d, repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert d.agent_state == want
    assert (tmp_path / "runs/states/round-0/state.json").exists()
    assert agent_state_meta(tmp_path / "runs", repo) == want  # round 1 was kept: the start state is unchanged


def test_A6_guards_new_run_does_not_distort_spend_on_resume(tmp_path, repo):
    class G(FakeDeps):
        guard_cost = 0.25

        def guards(self):
            self.spend.check("guards")
            self.run_before_guards = self.spend.run
            self.spend.charge(self.guard_cost)
            self.events.append("guards")

        def evaluate(self, *a, **k):
            self.run_at_eval.append(self.spend.run)
            return super().evaluate(*a, **k)

    d1 = G(tmp_path, replies=[reply(NEW_DIFF), RuntimeError("crash")], metrics={None: BASE})
    d1.run_at_eval = []
    with pytest.raises(RuntimeError):
        go(d1, repo, tmp_path, rounds=2)
    saved = json.loads((tmp_path / "runs/spend.json").read_text())["total_usd"]
    assert saved == pytest.approx(d1.spend.total)
    d2 = G(tmp_path, metrics={None: BASE})
    d2.run_at_eval = []
    go(d2, repo, tmp_path, rounds=2, approver=ScriptedApprover(["veto"] * 2))
    # resumed total = saved + this run's guards + this run's improver call: nothing double counted, nothing lost
    assert d2.spend.total == pytest.approx(saved + G.guard_cost + d2.llm.spent)
    assert json.loads((tmp_path / "runs/spend.json").read_text())["total_usd"] == pytest.approx(d2.spend.total)
    assert d1.run_before_guards == 0 and d2.run_before_guards == 0  # restored total never lands in the run bucket
    assert d1.run_at_eval[0] == 0  # the guards' spend is not charged to the baseline evaluation's run bucket
    # (later evaluations: run_phase1 itself starts every ARC run with new_run and its checkpoint's spend)


# ================= final review I5: stage replay is a go/no-go of the dry run =================

def _dry_cli(monkeypatch, tmp_path, repo, **kw):
    made = []

    def make(cfg, loop_dir, dry_run, topics):
        made.append(FakeDeps(tmp_path, budgets=cfg.budgets, **kw))
        return made[-1]
    monkeypatch.setattr(cli, "_make_deps", make)
    monkeypatch.setattr(cli, "REPO_ROOT", repo)
    monkeypatch.setattr(cli, "_approver", lambda: ScriptedApprover(["approve"]))
    return cli.main(["--dry-run", "--total-cap", "100", "--runs-dir", str(tmp_path / "runs")])


def _checks(tmp_path):
    return [r for r in read_rounds(tmp_path / "runs" / "dry") if r["step"] == "replay_check"]


def test_I5_dry_run_replay_ok_records_and_exits_0(tmp_path, repo, monkeypatch, capsys):
    assert _dry_cli(monkeypatch, tmp_path, repo, failures=GAPFAIL) == 0
    assert [r["result"] for r in _checks(tmp_path)] == ["ok"]
    assert "replay_check: ok" in capsys.readouterr().out


def test_I5_dry_run_replay_unavailable_exits_4(tmp_path, repo, monkeypatch, capsys):
    rc = _dry_cli(monkeypatch, tmp_path, repo, failures=GAPFAIL, replay_pass=lambda c, copy: OSError("no replay"))
    out = capsys.readouterr()
    assert rc == 4 and [r["result"] for r in _checks(tmp_path)] == ["unavailable"]
    assert "replay_check: unavailable" in out.out and "would drop every gated round after round 1" in out.err


def test_I5_dry_run_without_any_replay_is_not_a_go(tmp_path, repo, monkeypatch, capsys):
    assert _dry_cli(monkeypatch, tmp_path, repo) == 4  # no failure, no case: replay never exercised
    assert "replay_check: not_exercised" in capsys.readouterr().out


def test_I5_live_run_records_no_replay_check(tmp_path, repo):
    res = go(FakeDeps(tmp_path, failures=GAPFAIL), repo, tmp_path, approver=ScriptedApprover(["approve"]))
    assert res.replay_check is None and not [r for r in read_rounds(tmp_path / "runs") if r["step"] == "replay_check"]


def test_search_aborted_stops_loop_resumably_and_is_not_a_leak_event(tmp_path, repo):
    # E-L4: a rate limit is infrastructure, not a leak: no leak_events.jsonl, no exception, a stopped round row
    from navigator.systems.arc_runner import SearchAborted
    d = FakeDeps(tmp_path, failures=GAPFAIL, replay_pass=lambda c, copy: SearchAborted("16 of 30") if copy else True)
    res = go(d, repo, tmp_path)
    assert res.stop_reason == "search_aborted" and res.frozen is None
    assert not (tmp_path / "runs/leak_events.jsonl").exists()
    assert not done_rows(tmp_path)


# ---------------- real-label recall guard wiring (rev 3 task 5) ----------------

REC_BASE = {**BASE, "real_screen_recall": 0.9}
REC_FALL = {**BETTER, "real_screen_recall": 0.0}  # only the recall gets worse; the main gain is large


class RecallDeps(FakeDeps):
    def __init__(self, tmp_path, guard):
        super().__init__(tmp_path, metrics={None: REC_BASE, "Prefer specific gaps.\n": REC_FALL})
        self.cfg = CFG.model_copy(update={"loop": CFG.loop.model_copy(update={"real_label_guard": guard})})
        self.guard = guard

    def noise(self, agent_state):
        n = super().noise(agent_state)
        if self.guard:
            n.se_by_metric["real_screen_recall"] = 0.1
        return n


def test_real_label_guard_reaches_decide_and_protocol(tmp_path, repo):
    on = RecallDeps(tmp_path / "on", True)
    go(on, repo, tmp_path / "on")
    row = done_rows(tmp_path / "on")[0]
    assert row["outcome"] == "dropped" and "real-label screening recall got worse beyond noise" in row["reasons"]
    assert json.loads((tmp_path / "on/runs/protocol.json").read_text())["real_label_guard"] is True
    off = RecallDeps(tmp_path / "off", False)
    go(off, repo, tmp_path / "off", approver=ScriptedApprover(["approve"]))
    row = done_rows(tmp_path / "off")[0]
    assert row["outcome"] == "kept" and "real-label screening recall got worse beyond noise" not in row["reasons"]
    assert "real_label_guard" not in json.loads((tmp_path / "off/runs/protocol.json").read_text())


def test_noise_meta_follows_guard_and_missing_recall_means_none(tmp_path):
    from navigator.loop.deps import noise_meta
    f = tmp_path / "f"
    f.write_text("x")
    off = noise_meta(CFG, ["ML01"], ROOT / "navigator/config/base.yaml", f)
    cfg_on = CFG.model_copy(update={"loop": CFG.loop.model_copy(update={"real_label_guard": True})})
    on = noise_meta(cfg_on, ["ML01"], ROOT / "navigator/config/base.yaml", f)
    assert "real_label_guard" not in off and off["metrics"] == ["mean_match", "false_gap_rate", "specificity"]
    assert on["real_label_guard"] is True and on["metrics"][-1] == "real_screen_recall" and len(on["metrics"]) == 4
    mk = lambda t, rec: RunEval(topic=t, seed=0, run_dir="r", n_gaps=1, gaps=[], false_gap_flags=[], specific_flags=[],
                                metrics={**BASE, **({"real_screen_recall": rec} if rec is not None else {})})
    assert EvalResult(state_hash="h", topics=["a", "b"], seeds=[0], runs=[mk("a", 0.5), mk("b", 0.7)]
                      ).means()["real_screen_recall"] == pytest.approx(0.6)
    part = EvalResult(state_hash="h", topics=["a", "b"], seeds=[0], runs=[mk("a", 0.5), mk("b", None)]).means()
    assert part["real_screen_recall"] is None and part["mean_match"] == BASE["mean_match"]
    none = EvalResult(state_hash="h", topics=["a"], seeds=[0], runs=[mk("a", None)]).means()
    assert "real_screen_recall" not in none
