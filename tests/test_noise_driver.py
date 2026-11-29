"""Noise-floor driver (Task 20, Part B), with fakes only: no network, no Docker, no real LLM."""
import ast
import inspect
import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from tests.conftest import write_store

from navigator.config.loader import Budgets, load_config
from navigator.llm import BudgetExceeded, SpendTracker
from navigator.loop.deps import EvalResult, RealDeps, RunEval, noise_meta
from navigator.loop.gate import load_gate_noise
from navigator.loop.noise import DEFAULT_SINGLE_SEEDS, InvalidNoise, NoiseProtocolMismatch
from navigator.loop.state import LoopLocked, SpendCapMissing, StateMismatch, loop_lock
from navigator.scoring.freeze import JudgeNotFrozen
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.topics.loader import SplitChanged, TopicNotAllowed, TopicsChanged, load_split

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")
SPLIT = load_split()
BASE_YAML = ROOT / "navigator/config/base.yaml"
K = CFG.seeds


def _judge_prompt():
    from navigator.scoring.judge import PROMPT_PATH
    return PROMPT_PATH


class FakeDeps:
    def __init__(self, budgets=None, fail_after=None, flat=False):
        self.cfg = CFG
        self.spend = SpendTracker(budgets or Budgets(per_run_usd=1.0, per_round_usd=10.0, total_usd=20.0))
        self.eval_calls, self.events = [], []
        self.guard_error = self.judge_error = None
        self.fail_after, self.flat = fail_after, flat

    def guards(self):
        self.events.append("guards")
        if self.guard_error:
            raise self.guard_error

    def judge_frozen(self):
        self.events.append("judge")
        if self.judge_error:
            raise self.judge_error

    def evaluate(self, overrides_dir, config_path, topics, seeds, tag):
        if self.fail_after is not None and len(self.eval_calls) >= self.fail_after:
            raise BudgetExceeded("total cap hit: spent 20.0000 of 20.0 USD before call 'arc'")
        self.eval_calls.append({"ov": Path(overrides_dir), "cp": Path(config_path), "topics": list(topics),
                                "seeds": list(seeds), "tag": tag})
        runs = []
        for t in topics:
            for s in seeds:
                v = 0.0 if self.flat else (s % 7) * 0.1
                runs.append(RunEval(topic=t, seed=s, run_dir=f"/x/{t}/{s}", n_gaps=1, gaps=[], false_gap_flags=[],
                                    specific_flags=[], metrics={"mean_match": 5.0 + v, "false_gap_rate": 0.2 + v / 10,
                                                                "specificity": 0.6 - v / 10}))
        return EvalResult(state_hash=tag, topics=list(topics), seeds=list(seeds), runs=runs)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "navigator/loop/overrides").mkdir(parents=True)
    (r / "navigator/loop/overrides/README.md").write_text("readme\n")
    (r / "navigator/config").mkdir(parents=True)
    (r / "navigator/config/C.yaml").write_text((ROOT / "navigator/config/C.yaml").read_text())
    return r


@pytest.fixture(autouse=True)
def ready(tmp_path, monkeypatch):
    seed = tmp_path / "dev_seed"
    seed.mkdir()
    write_store(seed, '{"text": "dev lesson"}\n')
    monkeypatch.setattr("navigator.isolation.snapshot.DEV_SEED", seed)


def go(deps, tmp_path, repo, **kw):
    from navigator.noise_cli import run_noise
    kw.setdefault("dry_run", False)
    return run_noise(deps, runs_dir=tmp_path / "runs", repo_root=repo, **kw)


def agent_state(tmp_path, repo):
    from navigator.loop.deps import agent_state_meta
    return agent_state_meta(tmp_path / "runs", repo)


def gate_meta(tmp_path, repo):
    return noise_meta(CFG, SPLIT.dev, BASE_YAML, _judge_prompt(), agent_state(tmp_path, repo))


# ---------------- reuse of the loop's evaluate ----------------

def test_driver_uses_loop_evaluate_not_a_copy(tmp_path, repo, monkeypatch):
    from navigator import noise_cli
    d = FakeDeps()
    res = go(d, tmp_path, repo)
    assert res.written and len(d.eval_calls) == len(DEFAULT_SINGLE_SEEDS)
    for c, s in zip(d.eval_calls, DEFAULT_SINGLE_SEEDS):
        assert c["seeds"] == [s] and c["topics"] == list(SPLIT.dev)
        assert c["ov"] == repo / "navigator/loop/overrides" and c["cp"] == repo / "navigator/config/C.yaml"
    built = []
    monkeypatch.setattr(RealDeps, "build", classmethod(lambda cls, *a, **k: built.append((a, k)) or "deps"))
    assert noise_cli._make_deps(CFG, tmp_path / "runs", False) == "deps" and built
    tree = ast.parse(Path(noise_cli.__file__).read_text())
    names = [a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
    mods = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not {"run_phase1", "replay_stage", "score_system", "false_gap_rate", "specificity"} & set(names)
    assert not [m for m in mods if "scoring.metrics" in m or "future_pool" in m or "matcher" in m]
    assert "evaluate" in {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}  # deps.evaluate


def test_driver_evaluates_round0_snapshot_when_present_and_refuses_changed_tree(tmp_path, repo):
    from navigator.loop.state import write_state
    (repo / "navigator/loop/overrides/synthesis.md").write_text("changed\n")
    with pytest.raises(StateMismatch):  # not the unchanged agent, and no round-0 snapshot says what it was
        go(FakeDeps(), tmp_path, repo)
    s0 = tmp_path / "s0"
    (s0 / "ov").mkdir(parents=True)
    write_state(tmp_path / "runs", 0, s0 / "ov", repo / "navigator/config/C.yaml", {}, list(SPLIT.dev))
    d = FakeDeps()
    go(d, tmp_path, repo)
    assert d.eval_calls[0]["ov"] == tmp_path / "runs/states/round-0/overrides"


# ---------------- topics ----------------

def test_driver_dev_topics_only_and_refuses_test_topics(tmp_path, repo):
    d = FakeDeps()
    for dry in (True, False):
        with pytest.raises(TopicNotAllowed):
            go(d, tmp_path, repo, topics=[SPLIT.test[0]], dry_run=dry)
    with pytest.raises(TopicNotAllowed):  # live: the full dev list, never a subset
        go(d, tmp_path, repo, topics=SPLIT.dev[:2])
    with pytest.raises(TopicNotAllowed):  # dry: dry topics only
        go(d, tmp_path, repo, topics=SPLIT.dev[:1], dry_run=True)
    assert d.eval_calls == [] and d.events == []


def test_driver_dry_run_not_loadable_by_gate(tmp_path, repo):
    d = FakeDeps()
    res = go(d, tmp_path, repo, dry_run=True)
    assert res.path == tmp_path / "runs" / "dry" / "noise.json" and res.path.exists()
    assert not (tmp_path / "runs" / "noise.json").exists()
    assert {t for c in d.eval_calls for t in c["topics"]} == set(SPLIT.dry)
    with pytest.raises(NoiseProtocolMismatch):
        load_gate_noise(res.path, gate_meta(tmp_path, repo))


# ---------------- preconditions ----------------

def _raise(e):
    def f(*a, **k):
        raise e
    return f


def _existing_other_protocol(d, mp, tmp, repo):
    p = tmp / "runs" / "noise.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"se": 1, "repeat_means": [1, 2, 3], "seeds": [1, 2, 3], "sd": 1, "mean": 2,
                             "protocol": {"agent_model": "other"}}))


PRECONDITIONS = {
    "spend cap missing": (lambda d, mp, tmp, repo: setattr(d, "spend", SpendTracker(Budgets(
        per_run_usd=1.0, per_round_usd=30.0, total_usd=math.inf))), SpendCapMissing),
    "noise file of another protocol": (_existing_other_protocol, NoiseProtocolMismatch),
    "split changed": (lambda d, mp, tmp, repo: mp.setattr("navigator.noise_cli.assert_split_frozen",
                                                          _raise(SplitChanged("x"))), SplitChanged),
    "topics changed": (lambda d, mp, tmp, repo: mp.setattr("navigator.noise_cli.assert_topics_frozen",
                                                           _raise(TopicsChanged("x"))), TopicsChanged),
    "judge not frozen": (lambda d, mp, tmp, repo: setattr(d, "judge_error", JudgeNotFrozen("x")), JudgeNotFrozen),
    "lessons empty": (lambda d, mp, tmp, repo: [p.unlink() for p in (tmp / "dev_seed").glob("*.json*")],
                      EmptyLessonsStore),
    "not the unchanged agent": (lambda d, mp, tmp, repo: (repo / "navigator/loop/overrides/x.md").write_text("y"),
                                StateMismatch),
    "guards fail": (lambda d, mp, tmp, repo: setattr(d, "guard_error", RuntimeError("leak")), RuntimeError),
}


@pytest.mark.parametrize("name", list(PRECONDITIONS))
def test_driver_preconditions_fail_closed_each(name, tmp_path, repo, monkeypatch):
    d = FakeDeps()
    setup, exc = PRECONDITIONS[name]
    setup(d, monkeypatch, tmp_path, repo)
    with pytest.raises(exc):
        go(d, tmp_path, repo)
    assert d.eval_calls == []  # nothing evaluated, nothing spent on ARC or the judge
    if name != "guards fail":
        assert "guards" not in d.events  # the guards spend: only after every free check
    if name != "noise file of another protocol":
        assert not (tmp_path / "runs" / "noise.json").exists()


def test_driver_overwrite_replaces_other_protocol(tmp_path, repo):
    _existing_other_protocol(None, None, tmp_path, repo)
    res = go(FakeDeps(), tmp_path, repo, overwrite=True)
    assert res.written and load_gate_noise(res.path, gate_meta(tmp_path, repo)).n == 5


# ---------------- CLI: confirm-live, caps, cost estimate ----------------

def _cli(monkeypatch, argv, deps=None):
    from navigator import noise_cli
    order = []
    monkeypatch.setattr(noise_cli, "_make_deps", lambda *a: order.append("deps") or deps or FakeDeps())
    monkeypatch.setattr(noise_cli, "run_noise", lambda *a, **k: order.append("run") or noise_cli.NoiseRun(
        path=Path("x"), result=None, written=False, stop_reason="budget", stop_scope="total"))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = noise_cli.main(argv)
    return rc, order, buf.getvalue()


CAPS = ["--total-cap", "10", "--per-run-cap", "1", "--per-round-cap", "5"]


def test_driver_requires_confirm_live_and_caps(monkeypatch):
    for argv in (["--live", *CAPS],  # no --confirm-live
                 ["--live", "--confirm-live", "--total-cap", "10"],  # live needs all three caps
                 ["--live", "--confirm-live", "--total-cap", "10", "--per-run-cap", "1"],
                 ["--live", "--confirm-live", "--total-cap", "inf", "--per-run-cap", "1", "--per-round-cap", "5"],
                 ["--live", "--confirm-live", "--total-cap", "10", "--per-run-cap", "6", "--per-round-cap", "5"],
                 ["--dry-run"],  # a dry run still calls the LLMs: a total cap is required
                 ["--dry-run", "--total-cap", "nan"],
                 ["--live", "--confirm-live", *CAPS, "--estimator", "repeats", "--repeats", "2"]):
        rc, order, _ = _cli(monkeypatch, argv)
        assert rc == 2 and order == [], argv
    rc, order, _ = _cli(monkeypatch, ["--live", "--confirm-live", *CAPS])
    assert order == ["deps", "run"]


def test_driver_prints_cost_estimate_first(monkeypatch):
    rc, order, out = _cli(monkeypatch, ["--live", "--confirm-live", *CAPS])
    first = out.splitlines()[0]
    assert first.startswith("cost estimate") and f"{5 * len(SPLIT.dev)} ARC runs" in first
    _, _, out = _cli(monkeypatch, ["--live", "--confirm-live", *CAPS, "--estimator", "repeats", "--repeats", "3"])
    assert f"{3 * K * len(SPLIT.dev)} ARC runs" in out.splitlines()[0]


# ---------------- budget stop and resume ----------------

def test_driver_budget_stop_resumable(tmp_path, repo, monkeypatch):
    d = FakeDeps(fail_after=2)
    res = go(d, tmp_path, repo)
    assert res.stop_reason == "budget" and res.stop_scope == "total" and not res.written
    assert len(d.eval_calls) == 2 and not (tmp_path / "runs" / "noise.json").exists()
    d2 = FakeDeps()
    res = go(d2, tmp_path, repo)
    assert res.written and [c["seeds"] for c in d2.eval_calls] == [[s] for s in DEFAULT_SINGLE_SEEDS[2:]]
    d3 = FakeDeps()
    res = go(d3, tmp_path, repo)  # identical meta: resumed from the file, nothing re-run, guards not paid for
    assert res.resumed and d3.eval_calls == [] and "guards" not in d3.events
    from navigator import noise_cli
    rc, _, _ = _cli(monkeypatch, ["--live", "--confirm-live", *CAPS])
    assert rc == 3  # the CLI reports a budget stop with exit 3 (resumable)


# ---------------- meta, seeds, zero noise, lock, test split ----------------

def test_driver_meta_matches_what_gate_loads(tmp_path, repo):
    from navigator import noise_cli
    res = go(FakeDeps(), tmp_path, repo)
    assert noise_cli.driver_meta(CFG, SPLIT.dev, agent_state(tmp_path, repo)) == gate_meta(tmp_path, repo)
    g = load_gate_noise(res.path, gate_meta(tmp_path, repo))
    assert g.estimator == "single_seed_sd_over_sqrt_k" and g.n == 5
    real = RealDeps(CFG, tmp_path / "runs", dry_run=False, topics=SPLIT.dev, agent=None, judge_llm=None,
                    past_search=None, future_pool=None, noise_path=res.path)
    assert real.noise(agent_state(tmp_path, repo)) == g  # the loop's own loading path accepts the file
    assert noise_cli.RUNS_DIR / "noise.json" == ROOT / "runs" / "loop" / "noise.json"
    assert '"runs" / "loop" / "noise.json"' in inspect.getsource(RealDeps.build)  # the loop reads that file
    r2 = go(FakeDeps(), tmp_path / "b", repo, estimator="repeats", repeats=3)
    assert load_gate_noise(r2.path, gate_meta(tmp_path, repo)).estimator == "repeats_sd"


def test_driver_single_seed_default_seeds_disjoint(tmp_path, repo):
    d = FakeDeps()
    go(d, tmp_path, repo)
    used = [s for c in d.eval_calls for s in c["seeds"]]
    assert used == DEFAULT_SINGLE_SEEDS and not set(used) & set(range(K))
    d = FakeDeps()
    go(d, tmp_path / "r", repo, estimator="repeats", repeats=3)
    used = [s for c in d.eval_calls for s in c["seeds"]]
    assert len(d.eval_calls) == 3 and all(len(c["seeds"]) == K for c in d.eval_calls)
    assert len(set(used)) == 3 * K and not set(used) & set(range(K)) and not set(used) & set(DEFAULT_SINGLE_SEEDS)


def test_driver_zero_noise_requires_allow_zero_and_gate_still_refuses(tmp_path, repo):
    d = FakeDeps(flat=True)
    res = go(d, tmp_path, repo)
    assert not res.written and set(res.zero_metrics) == {"mean_match", "false_gap_rate", "specificity"}
    assert not (tmp_path / "runs" / "noise.json").exists()
    d2 = FakeDeps(flat=True)
    res = go(d2, tmp_path, repo, allow_zero=True)
    assert res.written and d2.eval_calls == []  # the evaluations were cached: no second spend
    with pytest.raises(InvalidNoise):
        load_gate_noise(res.path, gate_meta(tmp_path, repo))


def test_driver_lock_prevents_concurrent_with_loop(tmp_path, repo):
    d = FakeDeps()
    with loop_lock(tmp_path / "runs"):
        with pytest.raises(LoopLocked):
            go(d, tmp_path, repo)
    assert d.eval_calls == [] and d.events == []
    assert not (tmp_path / "runs" / "loop.lock").exists()


def test_driver_module_does_not_read_test_split():
    from navigator import noise_cli
    tree = ast.parse(Path(noise_cli.__file__).read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Subscript):
            assert not (isinstance(n.slice, ast.Constant) and n.slice.value == "test")
        if isinstance(n, ast.Attribute):
            assert n.attr != "test", ".test attribute"
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            assert "overfit" not in n.value


# ---------------- Task 21 Group A ----------------

def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_A1_noise_meta_includes_agent_state_hashes(tmp_path, repo):
    from navigator.loop.state import state_hash
    res = go(FakeDeps(), tmp_path, repo)
    proto = json.loads(res.path.read_text())["protocol"]
    assert proto["c_yaml_sha256"] == _sha(repo / "navigator/config/C.yaml")
    assert proto["state_sha256"] == state_hash(repo / "navigator/loop/overrides", repo / "navigator/config/C.yaml")
    assert proto["lessons_manifest_sha256"] == _sha(tmp_path / "dev_seed" / "MANIFEST.json")
    from navigator.loop.gate import REQUIRED_META
    assert {"c_yaml_sha256", "state_sha256", "lessons_manifest_sha256"} <= set(REQUIRED_META)
    with pytest.raises(ValueError):  # a meta without the agent state cannot be checked by the gate
        load_gate_noise(res.path, noise_meta(CFG, SPLIT.dev, BASE_YAML, _judge_prompt()))


@pytest.mark.parametrize("change", ["c_yaml", "lessons_manifest"])
def test_A1_gate_refuses_noise_measured_on_other_agent_state(change, tmp_path, repo):
    res = go(FakeDeps(), tmp_path, repo)
    real = RealDeps(CFG, tmp_path / "runs", dry_run=False, topics=SPLIT.dev, agent=None, judge_llm=None,
                    past_search=None, future_pool=None, noise_path=res.path)
    assert real.noise(agent_state(tmp_path, repo)).n == 5
    if change == "c_yaml":
        (repo / "navigator/config/C.yaml").write_text((repo / "navigator/config/C.yaml").read_text() + "# x\n")
    else:
        (tmp_path / "dev_seed" / "MANIFEST.json").write_text('{"n_lessons": 2}\n')
    with pytest.raises(NoiseProtocolMismatch):
        real.noise(agent_state(tmp_path, repo))


def test_A1_agent_state_uses_round0_snapshot_once_written(tmp_path, repo):
    from navigator.loop.state import write_state
    res = go(FakeDeps(), tmp_path, repo)
    before = agent_state(tmp_path, repo)
    write_state(tmp_path / "runs", 0, repo / "navigator/loop/overrides", repo / "navigator/config/C.yaml", {},
                list(SPLIT.dev))
    (repo / "navigator/loop/overrides/synthesis.md").write_text("a kept change\n")  # later rounds change the tree
    assert agent_state(tmp_path, repo) == before
    assert load_gate_noise(res.path, gate_meta(tmp_path, repo)).n == 5


def test_A2_rerun_on_allow_zero_file_exits_3_not_success(tmp_path, repo, monkeypatch, capsys):
    from navigator import noise_cli
    go(FakeDeps(flat=True), tmp_path, repo, allow_zero=True)
    res = go(FakeDeps(flat=True), tmp_path, repo)  # plain rerun: resumes the zero file
    assert res.resumed and set(res.zero_metrics) == {"mean_match", "false_gap_rate", "specificity"}
    monkeypatch.setattr(noise_cli, "_make_deps", lambda *a: FakeDeps(flat=True))
    monkeypatch.setattr(noise_cli, "run_noise", lambda *a, **k: res)
    rc = noise_cli.main(["--live", "--confirm-live", *CAPS])
    err = capsys.readouterr().err
    assert rc == 3 and "gate REFUSES this file" in err


def test_A5_driver_requires_lessons_manifest(tmp_path, repo):
    (tmp_path / "dev_seed" / "MANIFEST.json").unlink()
    d = FakeDeps()
    from navigator.isolation.snapshot import LessonsStoreCorrupt
    with pytest.raises(LessonsStoreCorrupt):  # lessons without a manifest cannot be verified (Task 21 B1)
        go(d, tmp_path, repo)
    assert d.eval_calls == [] and "guards" not in d.events


def test_A5_driver_and_devbaseline_share_store_helper():
    from navigator import noise_cli
    from navigator.loop import orchestrate as baseline
    for mod in (noise_cli, baseline):
        assert "has_frozen_store" in inspect.getsource(mod)


def test_A7_driver_resume_requires_same_seeds(tmp_path, repo):
    go(FakeDeps(), tmp_path, repo, estimator="repeats", repeats=3)
    with pytest.raises(NoiseProtocolMismatch):  # same protocol, different n: never the stored result
        go(FakeDeps(), tmp_path, repo, estimator="repeats", repeats=4)
