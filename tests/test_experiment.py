"""Test-topic experiment runner (Task 17a), with fakes only: no network, no Docker, no real LLM.

The module is imported as `ex` (never `from ... import test_topics`): pytest would collect a test_* function or a
Test* class imported into this namespace.
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import navigator.experiment as ex
from navigator.config.loader import Budgets, load_config
from navigator.experiment_deps import SystemOutput
from navigator.guards.models import LeakDetected
from navigator.isolation import snapshot as _snapshot
from navigator.llm import LLM, SpendTracker
from navigator.loop.state import (FrozenStateMismatch, LoopLocked, ProtocolChanged, SpendCapMissing, write_frozen_round,
                                  write_state, load_states)
from navigator.scoring import freeze
from navigator.scoring.freeze import FrozenMismatch
from navigator.systems.arc_runner import EmptyLessonsStore
from navigator.topics import loader
from navigator.topics.loader import SplitChanged, TopicsChanged, load_split, topic_area
from navigator.types import Gap, Paper, Scores

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")
SPLIT = load_split()
ALLOWED_SPLIT_READERS = {"experiment.py", "experiment_deps.py", "experiment_cli.py", "report.py"}
EXPERIMENT_MODULES = ("experiment.py", "experiment_deps.py", "experiment_cli.py")


# ---------------- fixtures ----------------

class JudgeTransport:
    def __init__(self):
        self.calls = 0

    def __call__(self, spec, system, user, seed, params):
        self.calls += 1
        return "{}", 10, 10, "stop"


class FakeDeps:
    """Records every capability call. run_system charges `unit_cost` after a cap check, like a real run."""

    def __init__(self, budgets=None, pool_sizes=None, unit_cost=0.0, fail_on_call=None):
        self.cfg = CFG
        self.spend = SpendTracker(budgets or CFG.budgets)
        self.judge_transport = JudgeTransport()
        self.judge_llm = LLM(CFG.judge, tracker=self.spend, transport=self.judge_transport)
        self.calls, self.areas, self.states = [], [], []
        self.pool_sizes, self.unit_cost, self.fail_on_call = pool_sizes or {}, unit_cost, fail_on_call
        self.guard_error = self.judge_error = None
        self.proto = {"base_yaml_scientific_sha256": "b", "judge_prompt_sha256": "j", "frozen_json_sha256": "f"}
        self.retrieved = {}

    def protocol(self):
        return dict(self.proto)

    def guards(self):
        self.calls.append(("guards",))
        if self.guard_error:
            raise self.guard_error

    def judge_frozen(self):
        if self.judge_error:
            raise self.judge_error

    def run_system(self, system, topic_id, area, seed, state):
        n = sum(c[0] == "run" for c in self.calls)
        if self.fail_on_call is not None and n == self.fail_on_call:
            raise RuntimeError("crash in the middle of the experiment")
        self.spend.check(f"run {system}")
        self.calls.append(("run", system, topic_id, seed))
        self.areas.append((topic_id, area))
        self.states.append((system, state))
        self.spend.charge(self.unit_cost)
        if system == "S":
            ids = self.retrieved[(topic_id, seed)]  # KeyError: S ran before A
        else:
            ids = [f"{system}-{topic_id}-{seed}-{i}" for i in range(3)]
            if system == "A":
                self.retrieved[(topic_id, seed)] = ids
        gaps = [Gap(text=f"{system} gap {i} on {area} seed {seed}", rank=i) for i in range(1, 4)]
        return SystemOutput(gaps=gaps, retrieved_ids=ids, n_dropped=0, parse_ok=True, status="ok", tokens=42)

    def build_pool(self, topic_id):
        self.calls.append(("pool", topic_id))
        n = self.pool_sizes.get(topic_id, 25)
        return [Paper(id=f"{topic_id}-p{i}", title="t", abstract="a", published="2025-09-01", source="arxiv")
                for i in range(n)]

    def score(self, topic_id, gaps, pools):
        self.calls.append(("score", topic_id, len(gaps)))
        self.judge_llm.complete("judge", "u", tag="judge", use_cache=False)
        return Scores(n_gaps=len(gaps), n_failed=0, mean_match=5.0, hit_rate=0.5, failure_share=0.0,
                      mean_match_penalized=4.0, false_gap_rate=0.1, specificity=0.9)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A loop runs dir with a frozen round (dev data only), a frozen judge record and a lessons store."""
    runs = tmp_path / "runs"
    ov = tmp_path / "ov"
    ov.mkdir()
    (ov / "synthesis.md").write_text("Prefer specific gaps.\n")
    cp = tmp_path / "C.yaml"
    # the frozen C.yaml differs from B.yaml in one allowlisted value, so the C-vs-B diff test has something to find
    cp.write_text((ROOT / "navigator/config/C.yaml").read_text().replace("quality_threshold: 4.0",
                                                                         "quality_threshold: 4.5"))
    write_state(runs, 0, ov, cp, {"mean_match": 5.0}, SPLIT.dev)
    write_frozen_round(runs, load_states(runs), {})
    fj = tmp_path / "frozen.json"
    fj.write_text(json.dumps({"mode": "array", "threshold": 7}))
    monkeypatch.setattr(freeze, "FROZEN_PATH", fj)
    seed = tmp_path / "dev_seed"
    seed.mkdir()
    (seed / "lessons.jsonl").write_text(json.dumps({"lesson": "x"}) + "\n")
    monkeypatch.setattr(_snapshot, "DEV_SEED", seed)
    return runs


def run(deps, runs, **kw):
    return ex.run_test_experiment(deps, runs_dir=runs, **kw)


# ---------------- static checks (hard rules 2 and 8, ruling 3 and 6) ----------------

def _tree(path: Path):
    return ast.parse(path.read_text())


def _split_test_reads(tree) -> list[ast.AST]:
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "test":
            out.append(n)
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "test":
            out.append(n)
    return out


def test_test_topics_come_from_split_and_only_here():
    assert ex.test_topics() == list(SPLIT.test) and len(ex.test_topics()) == 10
    tree = _tree(ROOT / "navigator/experiment.py")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_topics")
    inside = _split_test_reads(fn)
    assert len(inside) == 1 and len(_split_test_reads(tree)) == 1, "the split's test list is read in test_topics only"
    for mod in ("experiment_deps.py", "experiment_cli.py"):
        assert not _split_test_reads(_tree(ROOT / "navigator" / mod)), mod


def test_no_other_module_reads_split_test():
    # topics/loader.py defines Split (builds it from split.json) and uses .test only to REFUSE test topics in
    # allowed_topic_set; it is the defining module, not a reader (decisions.md)
    exempt = ALLOWED_SPLIT_READERS | {"topics/loader.py"}
    for f in sorted((ROOT / "navigator").rglob("*.py")):
        rel = f.relative_to(ROOT / "navigator").as_posix()
        if rel in exempt:
            continue
        assert not _split_test_reads(_tree(f)), f"{rel} reads the test split"


def _imports(tree) -> set[str]:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            out.add(n.module)
            out |= {f"{n.module}.{a.name}" for a in n.names}
    return out


def test_loop_modules_do_not_import_experiment_and_vice_versa():
    for f in sorted((ROOT / "navigator/loop").glob("*.py")):
        tree = _tree(f)
        assert not any(m.startswith(("navigator.experiment", "navigator.report")) for m in _imports(tree)), f.name
        assert not any(isinstance(n, ast.Constant) and isinstance(n.value, str) and "test_eval" in n.value
                       for n in ast.walk(tree)), f"{f.name} names test_eval"
    banned = ("navigator.loop.orchestrate", "navigator.loop.improver", "navigator.loop.__main__")
    for mod in EXPERIMENT_MODULES:
        imps = _imports(_tree(ROOT / "navigator" / mod))
        assert not any(m.startswith(banned) for m in imps), mod
    code = ("import sys, navigator.experiment, navigator.experiment_deps, navigator.experiment_cli; "
            f"bad = [m for m in {banned!r} if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# ---------------- one-shot and protocol ----------------

def test_done_json_blocks_rerun(env):
    out = env / "test_eval"
    out.mkdir()
    (out / "DONE.json").write_text("{}")
    deps = FakeDeps()
    with pytest.raises(ex.TestEvalAlreadyRun):
        run(deps, env)
    assert deps.calls == [] and deps.spend.total == 0


def test_resume_refuses_changed_protocol(env):
    deps = FakeDeps()
    deps.guard_error = LeakDetected("stop after the protocol was written")
    with pytest.raises(LeakDetected):
        run(deps, env)
    assert (env / "test_eval" / "protocol.json").exists()
    deps2 = FakeDeps()
    deps2.proto["judge_prompt_sha256"] = "changed"
    with pytest.raises(ProtocolChanged, match="judge_prompt_sha256"):
        run(deps2, env)
    assert deps2.calls == []


def test_protocol_covers_the_ruled_fields(env):
    deps = FakeDeps()
    deps.guard_error = LeakDetected("stop")
    with pytest.raises(LeakDetected):
        run(deps, env)
    proto = json.loads((env / "test_eval" / "protocol.json").read_text())
    for k in ("base_yaml_scientific_sha256", "judge_prompt_sha256", "frozen_json_sha256", "frozen_round_sha256",
              "frozen_state_sha256", "agent", "judge", "seeds", "topics", "systems", "T", "scoring_date",
              "split_sha256"):
        assert k in proto, k
    assert proto["topics"] == list(SPLIT.test) and proto["seeds"] == [0, 1, 2]
    assert "tpm" not in proto["agent"] and "budgets" not in proto


def _lock_held(env, deps):
    (env / "loop.lock").write_text(json.dumps({"pid": os.getpid(), "started": "x"}))


PRECONDITIONS = {
    "split_changed": (lambda env, d, mp, tmp: mp.setattr(loader, "LOCK_PATH", _write(tmp / "s.lock", "0" * 64)),
                      SplitChanged),
    "topics_changed": (lambda env, d, mp, tmp: mp.setattr(loader, "TOPICS_LOCK_PATH", _write(tmp / "t.lock", "0" * 64)),
                       TopicsChanged),
    "judge_not_frozen": (lambda env, d, mp, tmp: freeze.FROZEN_PATH.unlink(), ex.MissingInput),
    "judge_contract_mismatch": (lambda env, d, mp, tmp: setattr(d, "judge_error", FrozenMismatch("prompt changed")),
                                FrozenMismatch),
    "frozen_round_missing": (lambda env, d, mp, tmp: (env / "frozen_round.json").unlink(), ex.MissingInput),
    "frozen_state_hash_mismatch": (lambda env, d, mp, tmp: (env / "states/round-0/C.yaml").write_text("x: 1\n"),
                                   FrozenStateMismatch),
    "lessons_empty": (lambda env, d, mp, tmp: (_snapshot.DEV_SEED / "lessons.jsonl").unlink(), EmptyLessonsStore),
    "cap_missing": (lambda env, d, mp, tmp: setattr(d, "spend", SpendTracker(Budgets(per_run_usd=1, per_round_usd=2,
                                                                                     total_usd=float("inf")))),
                    SpendCapMissing),
    "lock_held": (lambda env, d, mp, tmp: _lock_held(env, d), LoopLocked),
    "guards_fail": (lambda env, d, mp, tmp: setattr(d, "guard_error", LeakDetected("quiz leaked")), LeakDetected),
}


def _write(p: Path, text: str) -> Path:
    p.write_text(text)
    return p


@pytest.mark.parametrize("case", sorted(PRECONDITIONS))
def test_preconditions_fail_closed_each(env, monkeypatch, tmp_path, case):
    deps = FakeDeps()
    breaker, err = PRECONDITIONS[case]
    breaker(env, deps, monkeypatch, tmp_path)
    with pytest.raises(err):
        run(deps, env)
    assert not [c for c in deps.calls if c[0] != "guards"], "nothing may run when a precondition fails"
    assert deps.spend.total == 0 and deps.judge_transport.calls == 0
    assert not (env / "test_eval" / "DONE.json").exists()
    assert ("guards",) not in deps.calls or case == "guards_fail", "the guards (they spend) run last"


def test_refuses_systems_without_a_and_wrong_seeds(env):
    with pytest.raises(ValueError):
        run(FakeDeps(), env, systems=("S", "B"))
    with pytest.raises(ValueError):
        run(FakeDeps(), env, seeds=2)


# ---------------- the runner (core, FakeDeps) ----------------

N_UNITS = 4 * 10 * 3  # systems x test topics x seeds


def _units(calls):
    return [c for c in calls if c[0] == "run"]


def test_full_run_writes_every_unit_and_done(env):
    deps = FakeDeps()
    res = run(deps, env)
    out = env / "test_eval"
    assert res.done is not None and res.stop_reason is None and res.units_run == N_UNITS
    assert len(_units(deps.calls)) == N_UNITS
    for sub in ("gaps", "scores"):
        assert len(list((out / sub).rglob("seed*.json"))) == N_UNITS, sub
    assert len(list((out / "pools").glob("*.json"))) == 10 and len(list((out / "nulls").glob("*.json"))) == 10
    done = json.loads((out / "DONE.json").read_text())
    assert done["protocol_hash"] and done["counts"]["gap_units"] == N_UNITS and done["excluded_topics"] == []
    assert done["started"] and done["finished"] and done["pool_sizes"] == {t: 25 for t in SPLIT.test}
    with pytest.raises(ex.TestEvalAlreadyRun):
        run(FakeDeps(), env)


def test_incomplete_run_resumes_without_respending_finished_units(env):
    deps = FakeDeps(fail_on_call=7)
    with pytest.raises(RuntimeError, match="crash"):
        run(deps, env)
    first = _units(deps.calls)
    assert len(first) == 7 and not (env / "test_eval" / "DONE.json").exists()
    deps2 = FakeDeps()
    deps2.retrieved = dict(deps.retrieved)  # A's retrieved papers live on disk in the real deps
    res = run(deps2, env)
    second = _units(deps2.calls)
    assert not set(first) & set(second), "a finished unit was run again"
    assert len(first) + len(second) == N_UNITS and res.done is not None


def test_a_runs_before_s_and_s_reads_a_retrieved_same_seed(env):
    deps = FakeDeps()
    run(deps, env)
    seq = _units(deps.calls)
    for t in SPLIT.test:
        for k in range(3):
            assert seq.index(("run", "A", t, k)) < seq.index(("run", "S", t, k))
            a = json.loads((env / f"test_eval/gaps/A/{t}/seed{k}.json").read_text())
            s = json.loads((env / f"test_eval/gaps/S/{t}/seed{k}.json").read_text())
            assert s["retrieved_ids"] == a["retrieved_ids"] and a["retrieved_ids"][0].endswith(f"-{k}-0")
    assert [c for c in deps.calls if c[0] == "pool"] == [("pool", t) for t in SPLIT.test]
    first_score = next(i for i, c in enumerate(deps.calls) if c[0] == "score")
    assert first_score > max(i for i, c in enumerate(deps.calls) if c[0] in ("run", "pool"))


def test_experiment_agent_receives_area_only(env):
    deps = FakeDeps()
    run(deps, env)
    assert {a for _, a in deps.areas} == {topic_area(t) for t in SPLIT.test}
    assert all(area == topic_area(t) and area != t for t, area in deps.areas)


def test_pool_under_20_topic_excluded_no_judge_calls(env):
    small = SPLIT.test[3]
    deps = FakeDeps(pool_sizes={small: 19})
    res = run(deps, env)
    assert not [c for c in deps.calls if c[0] == "score" and c[1] == small], "an excluded topic got judge calls"
    assert deps.judge_transport.calls == len([c for c in deps.calls if c[0] == "score"])
    sc = json.loads((env / f"test_eval/scores/C/{small}/seed0.json").read_text())["scores"]
    assert sc["excluded"] is True and sc["mean_match"] is None and "19" in sc["excluded_reason"]
    assert json.loads((env / f"test_eval/nulls/{small}.json").read_text())["restate_topic"]["excluded"] is True
    assert res.done["excluded_topics"] == [small] and res.done["pool_sizes"][small] == 19


def test_nulls_scored_per_topic(env):
    deps = FakeDeps()
    run(deps, env)
    topics = list(SPLIT.test)
    for i, t in enumerate(topics):
        rec = json.loads((env / f"test_eval/nulls/{t}.json").read_text())
        other = topics[(i + 1) % len(topics)]
        assert rec["other_topic_source"] == {"topic": other, "system": "A", "seed": 0}
        assert rec["other_topic"]["mean_match"] == 5.0 and rec["restate_topic"]["n_gaps"] == 1
    # every topic: 12 system units plus the two null lists, all scored against the topic's own pool
    per_topic = [c for c in deps.calls if c[0] == "score" and c[1] == topics[0]]
    assert len(per_topic) == 4 * 3 + 2 and per_topic[-1] == ("score", topics[0], 1)


def test_budget_stop_resumable_never_writes_done(env):
    deps = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=5, total_usd=5), unit_cost=1.0)
    res = run(deps, env)
    out = env / "test_eval"
    assert res.stop_reason == "budget" and res.stop_scope == "total" and res.done is None
    assert not (out / "DONE.json").exists() and len(_units(deps.calls)) == 5
    assert json.loads((out / "spend.json").read_text())["total_usd"] == 5
    deps2 = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=500, total_usd=500), unit_cost=1.0)
    deps2.retrieved = dict(deps.retrieved)
    res2 = run(deps2, env)
    assert res2.done is not None and len(_units(deps2.calls)) == N_UNITS - 5
    assert deps2.spend.total == pytest.approx(N_UNITS + deps2.judge_llm.spent)  # the restored total carried across invocations


def test_unit_files_have_provenance_and_no_keys(env, monkeypatch):
    for k in ("GROQ_API_KEY", "ANTHROPIC_API_KEY", "SEMANTIC_SCHOLAR_API_KEY"):
        monkeypatch.setenv(k, f"sk-{k}-SECRETVALUE")
    run(FakeDeps(), env)
    out = env / "test_eval"
    for f in [*(out / "gaps").rglob("*.json"), *(out / "scores").rglob("*.json"), *(out / "nulls").glob("*.json")]:
        rec = json.loads(f.read_text())
        prov = rec["provenance"]
        for k in ("agent_model", "judge_model", "prompts", "protocol_hash", "started", "ended", "tokens",
                  "cost_usd"):
            assert k in prov, (f, k)
        assert prov["agent_model"] == f"{CFG.agent.provider}/{CFG.agent.model}"
        assert prov["judge_model"] == f"{CFG.judge.provider}/{CFG.judge.model}"
        assert prov["prompts"] == {"judge_prompt_sha256": "j"}
        if "seed" in rec:
            assert {rec["system"], rec["topic"], rec["seed"]} and prov["system"] == rec["system"]
    for f in out.rglob("*"):
        if f.is_file():
            text = f.read_text()
            assert "SECRETVALUE" not in text and "api_key" not in text.lower(), f


def test_all_unit_writes_atomic(env, monkeypatch):
    from navigator.loop import state
    written = []
    real = state.atomic_write_text

    def spy(path, text):
        written.append(Path(path))
        real(path, text)
    monkeypatch.setattr(state, "atomic_write_text", spy)
    monkeypatch.setattr(ex, "atomic_write_text", spy)
    run(FakeDeps(), env)
    out = env / "test_eval"
    files = {f for f in out.rglob("*") if f.is_file()}
    assert files - set(written) == {out / "DONE.json"}  # DONE.json: exclusive link, never a replace
    assert not [f for f in files if f.name.endswith(".tmp")]


# ---------------- the real wiring (RealExperimentDeps with fake runners) ----------------

class FakeRunners:
    def __init__(self):
        self.phase1, self.s = [], []

    def run_phase1(self, system, topic, seed, run_dir, **kw):
        from navigator.loop.trace import StageTrace
        from navigator.types import Phase1Result
        self.phase1.append((system, topic, seed, Path(run_dir), kw))
        res = Phase1Result(gaps=[Gap(text=f"{system} gap", rank=1)], n_dropped=1,
                           retrieved=[Paper(id=f"{system}-{seed}-{i}", title=f"deep nets {i}", abstract="graph nets",
                                            published="2024-01-01", source="arxiv") for i in range(2)])
        Path(run_dir).mkdir(parents=True, exist_ok=True)
        (Path(run_dir) / "result.json").write_text(res.model_dump_json())
        rec = StageTrace(stage=1, inputs={}, outputs={}, cost_usd=0.0,
                         tool_calls=[{"kind": "llm", "input_tokens": 5, "output_tokens": 7, "cost_usd": 0.0}])
        (Path(run_dir) / "trace.jsonl").write_text(rec.model_dump_json() + "\n")
        return res

    def run_S(self, topic, papers, llm, *, cfg=None, seed=None, **kw):
        self.s.append((topic, [p.id for p in papers], llm, cfg, seed))
        return [Gap(text="s gap", rank=1)]


class FakePool:
    def __init__(self):
        self.calls = []

    def build(self, topic, key_terms):
        self.calls.append((topic, key_terms))
        return []


@pytest.fixture
def real(env):
    from navigator.experiment_deps import RealExperimentDeps
    from navigator.systems.factory import Agent
    tr = SpendTracker(CFG.budgets)
    agent = Agent(LLM(CFG.agent, tracker=tr, transport=JudgeTransport()), None, tr)
    judge = LLM(CFG.judge, tracker=tr, transport=JudgeTransport())
    fr = FakeRunners()
    deps = RealExperimentDeps(CFG, env, agent=agent, judge_llm=judge, past_search=object(), future_pool=FakePool(),
                              run_phase1=fr.run_phase1, run_S=fr.run_S)
    return deps, fr, ex.load_frozen_state(env)


def test_real_s_reads_a_retrieved_same_seed_and_refuses_before_a(real):
    deps, fr, state = real
    t = SPLIT.test[0]
    with pytest.raises(ex.MissingInput):
        deps.run_system("S", t, topic_area(t), 1, state)
    deps.run_system("A", t, topic_area(t), 0, state)
    deps.run_system("A", t, topic_area(t), 1, state)
    out = deps.run_system("S", t, topic_area(t), 1, state)
    assert fr.s[-1][1] == ["A-1-0", "A-1-1"] and out.retrieved_ids == ["A-1-0", "A-1-1"]
    assert fr.s[-1][4] == 1 and out.n_dropped is None


def test_real_agent_receives_area_only(real):
    deps, fr, state = real
    t = SPLIT.test[0]
    for s in ("A", "S", "B", "C"):
        deps.run_system(s, t, topic_area(t), 0, state)
    assert [c[1] for c in fr.phase1] == [topic_area(t)] * 3 and fr.s[0][0] == topic_area(t)
    for c in fr.phase1:
        assert t not in json.dumps({k: str(v) for k, v in c[4].items() if k not in ("config_path", "states_dir",
                                                                                     "overrides_dir")})
    assert fr.phase1[0][3] == deps.out / "arc" / "A" / t / "seed0"


def test_systems_use_same_agent_model_and_budget(real):
    deps, fr, state = real
    t = SPLIT.test[0]
    for s in ("A", "S", "B", "C"):
        deps.run_system(s, t, topic_area(t), 0, state)
    agents = {id(c[4]["agent"]) for c in fr.phase1}
    cfgs = [c[4]["cfg"] for c in fr.phase1] + [fr.s[0][3]]
    assert agents == {id(deps.agent)} and fr.s[0][2] is deps.agent.llm
    assert all(c is deps.cfg for c in cfgs) and all(c[4]["allow_empty_lessons"] is False for c in fr.phase1)
    assert deps.judge_llm.tracker is deps.agent.tracker is deps.spend  # one tracker: one per-run and total cap


def _flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _effective(deps, system, state, tmp):
    import yaml
    from navigator.systems.arc_runner import prepare_arc_config
    kw = deps.phase1_kwargs(system, state)
    snap = _snapshot.snapshot_for(system, "graph learning", 0, tmp / system)
    prepare_arc_config(system, snap, kw.get("overrides_dir"), kw.get("config_path"))
    cfg = _flat(yaml.safe_load((snap / "arc_config.yaml").read_text()))
    evo = {p.name: p.read_text().count("\n") for p in (snap / "evolution").glob("*")}
    extra = {p.name: p.read_text() for p in (snap / "prompts" / "extra").glob("*")} if (snap / "prompts/extra").exists() else {}
    return kw, cfg, evo, extra


def test_b_differs_from_a_only_by_lessons(real, tmp_path):
    deps, _, state = real
    kwa, a, evo_a, ex_a = _effective(deps, "A", state, tmp_path)
    kwb, b, evo_b, ex_b = _effective(deps, "B", state, tmp_path)
    assert kwa == kwb and a == b and ex_a == ex_b == {}
    assert evo_a == {} and evo_b == {"lessons.jsonl": 1}


def test_c_differs_from_b_only_by_frozen_state_files(real, tmp_path):
    deps, _, state = real
    kwb, b, evo_b, _ = _effective(deps, "B", state, tmp_path)
    kwc, c, evo_c, extra = _effective(deps, "C", state, tmp_path)
    assert {k for k in kwb.keys() | kwc.keys() if kwb.get(k) != kwc.get(k)} == {"overrides_dir", "config_path",
                                                                                "states_dir"}
    assert kwc["overrides_dir"] == state.overrides_dir and kwc["config_path"] == state.config_path
    # B has no extra prompts (a leaf {}); C has exactly the frozen state's override file
    assert {k for k in b.keys() | c.keys() if b.get(k) != c.get(k)} == {
        "research.quality_threshold", "prompts.extra_prompts", "prompts.extra_prompts.synthesis"}
    assert b["prompts.extra_prompts"] == {} and "prompts.extra_prompts" not in c
    assert c["prompts.extra_prompts.synthesis"] == "/work/prompts/extra/synthesis.md"
    assert c["research.quality_threshold"] == 4.5 and b["research.quality_threshold"] == 4.0
    assert extra == {"synthesis.md": "Prefer specific gaps.\n"} and evo_c == evo_b


def test_real_pool_uses_a_retrieved_key_terms_all_seeds(real):
    deps, fr, state = real
    t = SPLIT.test[0]
    with pytest.raises(ex.MissingInput):
        deps.build_pool(t)
    for k in range(3):
        deps.run_system("A", t, topic_area(t), k, state)
    deps.build_pool(t)
    topic, terms = deps.future.calls[-1]
    assert topic == topic_area(t) and "graph" in terms and "deep" in terms


def test_real_tokens_from_arc_trace(real):
    deps, _, state = real
    t = SPLIT.test[0]
    assert deps.run_system("B", t, topic_area(t), 0, state).tokens == 12


def test_scoring_uses_frozen_threshold_and_mode(real, monkeypatch):
    from navigator.scoring import metrics
    deps, _, _ = real
    seen = []

    def rec(name, value):
        def fn(*a, **kw):
            seen.append((name, kw))
            return value(*a) if callable(value) else value
        return fn
    t = SPLIT.test[0]
    monkeypatch.setattr(metrics, "score_system", rec("score_system", lambda g, p, llm: {t: Scores(n_gaps=1, n_failed=0,
                                                                                                 mean_match=3.0)}))
    monkeypatch.setattr(metrics, "false_gap_rate", rec("false_gap_rate", 0.25))
    monkeypatch.setattr(metrics, "specificity", rec("specificity", 0.75))
    pools = {t: [], SPLIT.test[1]: []}
    sc = deps.score(t, [Gap(text="g", rank=1)], pools)
    assert sc.mean_match == 3.0 and sc.false_gap_rate == 0.25 and sc.specificity == 0.75
    assert [n for n, _ in seen] == ["score_system", "false_gap_rate", "specificity"]
    for _, kw in seen:
        assert kw["require_frozen"] is True and kw.get("threshold") is None and kw.get("mode") is None
    assert seen[2][1]["own_topic"] == t


def test_scoring_refuses_without_frozen_judge(real):
    deps, _, _ = real
    freeze.FROZEN_PATH.unlink()
    t = SPLIT.test[0]
    pool = [Paper(id=f"p{i}", title="t", abstract="a", published="2025-09-01", source="arxiv") for i in range(25)]
    with pytest.raises(freeze.JudgeNotFrozen):
        deps.score(t, [Gap(text="a real gap", rank=1)], {t: pool})
    assert deps.judge_llm.spent == 0


def test_real_protocol_hashes_the_inputs(real):
    deps, _, _ = real
    p1 = deps.protocol()
    for k in ("base_yaml_scientific_sha256", "a_yaml_sha256", "b_yaml_sha256", "judge_prompt_sha256",
              "judge_py_sha256", "s_prompt_sha256", "arc_base_prompts_sha256", "lessons_sha256"):
        assert len(p1[k]) == 64, k
    (_snapshot.DEV_SEED / "more.jsonl").write_text("{}\n")
    assert deps.protocol()["lessons_sha256"] != p1["lessons_sha256"]


# ---------------- CLI ----------------

@pytest.mark.parametrize("argv", [
    ["--total-cap", "10"],  # no --confirm-live
    ["--confirm-live"],  # no cap
    ["--confirm-live", "--total-cap", "inf"],
    ["--confirm-live", "--total-cap", "0"],
    ["--confirm-live", "--total-cap", "10", "--per-run-cap", "nan"],
    ["--confirm-live", "--total-cap", "10", "--per-run-cap", "20"],  # per_run > total
])
def test_cli_requires_confirm_live_and_caps(argv, monkeypatch, capsys):
    from navigator import experiment_cli as cli
    built = []
    monkeypatch.setattr(cli, "_make_deps", lambda cfg, runs_dir: built.append(cfg))
    assert cli.main(argv) == 2
    assert built == [] and "refusing" in capsys.readouterr().err


def test_cli_budget_stop_exit_3_names_scope_and_caps_override(tmp_path, monkeypatch, capsys):
    from navigator import experiment_cli as cli
    seen = {}

    class D:
        spend = SpendTracker(CFG.budgets)

    def fake_make(cfg, runs_dir):
        seen["budgets"], seen["runs_dir"] = cfg.budgets, runs_dir
        return D()

    def fake_run(deps, *, runs_dir, seeds, break_lock):
        seen["seeds"], seen["break_lock"] = seeds, break_lock
        return ex.ExperimentResult(out=runs_dir / "test_eval", stop_reason="budget", stop_scope="per_run")
    monkeypatch.setattr(cli, "_make_deps", fake_make)
    monkeypatch.setattr(cli, "run_test_experiment", fake_run)
    rc = cli.main(["--confirm-live", "--total-cap", "40", "--per-run-cap", "2", "--runs-dir", str(tmp_path),
                   "--break-lock"])
    err = capsys.readouterr().err
    assert rc == 3 and "per_run" in err and "--per-run-cap" in err and "resumable" in err
    assert seen["budgets"] == Budgets(per_run_usd=2, per_round_usd=30, total_usd=40)
    assert seen["seeds"] == CFG.seeds and seen["break_lock"] is True and seen["runs_dir"] == tmp_path


def test_cli_done_exit_0_prints_no_scores(tmp_path, monkeypatch, capsys):
    from navigator import experiment_cli as cli

    class D:
        spend = SpendTracker(CFG.budgets)
    done = {"counts": {"gap_units": 120}, "excluded_topics": ["ML09"], "protocol_hash": "abc"}
    monkeypatch.setattr(cli, "_make_deps", lambda cfg, runs_dir: D())
    monkeypatch.setattr(cli, "run_test_experiment",
                        lambda deps, **kw: ex.ExperimentResult(out=tmp_path, done=done, units_run=3))
    assert cli.main(["--confirm-live", "--total-cap", "40", "--runs-dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "ML09" in out and "mean_match" not in out


def test_cli_refuses_a_second_run(tmp_path, monkeypatch, capsys):
    from navigator import experiment_cli as cli

    class D:
        spend = SpendTracker(CFG.budgets)

    def again(deps, **kw):
        raise ex.TestEvalAlreadyRun("DONE.json exists")
    monkeypatch.setattr(cli, "_make_deps", lambda cfg, runs_dir: D())
    monkeypatch.setattr(cli, "run_test_experiment", again)
    assert cli.main(["--confirm-live", "--total-cap", "40", "--runs-dir", str(tmp_path)]) == 2
    assert "never rerun" in capsys.readouterr().err
