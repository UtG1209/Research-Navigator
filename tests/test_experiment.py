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

from tests.conftest import write_store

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
HEAD = {"sha": "h1"}  # the faked git HEAD of the env fixture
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
        self.guard_error = None
        self.on_guards = None
        self.proto = {"base_yaml_scientific_sha256": "b", "judge_prompt_sha256": "j", "frozen_json_sha256": "f"}
        self.retrieved = {}
        self.n_gaps = {}

    def protocol(self):
        return dict(self.proto)

    def guards(self):
        self.calls.append(("guards",))
        if self.on_guards:
            self.on_guards(self)
        if self.guard_error:
            raise self.guard_error

    def judge_frozen(self):
        from navigator.experiment_deps import RealExperimentDeps
        RealExperimentDeps.judge_frozen(self)  # the REAL contract check against frozen.json (M-7)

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
        n_gaps = self.n_gaps.get((system, topic_id, seed), 3)
        gaps = [Gap(text=f"{system} gap {i} on {area} seed {seed}", rank=i) for i in range(1, n_gaps + 1)]
        return SystemOutput(gaps=gaps, retrieved_ids=ids, n_dropped=0, parse_ok=True, status="ok", tokens=42)

    def build_pool(self, topic_id):
        self.calls.append(("pool", topic_id))
        n = self.pool_sizes.get(topic_id, 25)
        pool = [Paper(id=f"{topic_id}-p{i}", title="t", abstract="a", published="2025-09-01", source="arxiv")
                for i in range(n)]
        return pool, {"queries": [topic_area(topic_id)], "key_terms": [], "cap": 500, "size": n}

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
    from navigator.scoring.judge import PROMPT_PATH
    fj = tmp_path / "frozen.json"
    fj.write_text(json.dumps(freeze.frozen_record(prompt_path=PROMPT_PATH, mode="array", threshold=7,
                                                  model=CFG.judge.model, provider=CFG.judge.provider)))
    monkeypatch.setattr(freeze, "FROZEN_PATH", fj)
    monkeypatch.setattr(ex, "ATTEMPTS_LOG", tmp_path / "repo_runs" / "experiment_attempts.jsonl")
    monkeypatch.setattr(ex, "git_head", lambda: HEAD["sha"])
    HEAD["sha"] = "h1"
    seed = tmp_path / "dev_seed"
    seed.mkdir()
    write_store(seed, json.dumps({"lesson": "x"}) + "\n")
    monkeypatch.setattr(_snapshot, "DEV_SEED", seed)
    return runs


def run(deps, runs, **kw):
    return ex.run_test_experiment(deps, runs_dir=runs, **kw)


# ---------------- static checks (hard rules 2 and 8, ruling 3 and 6) ----------------

def _tree(path: Path):
    return ast.parse(path.read_text())


def _is_test(n) -> bool:
    return isinstance(n, ast.Constant) and n.value == "test"


def _split_test_reads(tree) -> list[ast.AST]:
    """.test, x["test"], getattr(x, "test"[, d]) and x.get("test"[, d])."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "test":
            out.append(n)
        if isinstance(n, ast.Subscript) and _is_test(n.slice):
            out.append(n)
        if isinstance(n, ast.Call) and len(n.args) >= 2 and isinstance(n.func, ast.Name) and n.func.id == "getattr" \
                and _is_test(n.args[1]):
            out.append(n)
        if isinstance(n, ast.Call) and n.args and isinstance(n.func, ast.Attribute) and n.func.attr == "get" \
                and _is_test(n.args[0]):
            out.append(n)
        # Task 21 B5: .pop("test"), .setdefault("test"), get/pop(key="test"), operator.attrgetter("test")
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("pop", "setdefault") \
                and n.args and _is_test(n.args[0]):
            out.append(n)
        if isinstance(n, ast.Call) and any(k.arg in ("key", "name") and _is_test(k.value) for k in n.keywords):
            out.append(n)
        if isinstance(n, ast.Call) and _call_name(n) in ("attrgetter", "itemgetter") and any(map(_is_test, n.args)):
            out.append(n)
    return out


def _call_name(n: ast.Call) -> str | None:
    return n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else None


def _dynamic_reads(tree) -> list[ast.AST]:
    """Computed access that could reach split.test without the literal: getattr(x, name) with a non-literal name,
    vars(x) and x.__dict__ (Task 21 B5). Suspicious outside REVIEWED_DYNAMIC."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and _call_name(n) == "getattr" and len(n.args) >= 2 \
                and not isinstance(n.args[1], ast.Constant):
            out.append(n)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "vars":
            out.append(n)
        if isinstance(n, ast.Attribute) and n.attr == "__dict__":
            out.append(n)
    return out


# reviewed computed-access uses (none touches a Split): Budgets / SpendTracker scopes, gate metrics, pair fields,
# the config loader's ModelSpec fields, and vars() of labeling's ArrayVsPair result
REVIEWED_DYNAMIC = {"config/loader.py", "llm.py", "loop/gate.py", "labeling/make_pairs.py", "labeling/cli.py"}


LOADER_SPLIT_FUNCTIONS = {"load_split", "allowed_topic_set"}  # build Split; refuse test topics (M-1)


def test_test_topics_come_from_split_and_only_here():
    assert ex.test_topics() == list(SPLIT.test) and len(ex.test_topics()) == 10
    tree = _tree(ROOT / "navigator/experiment.py")
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "test_topics")
    inside = _split_test_reads(fn)
    assert len(inside) == 1 and len(_split_test_reads(tree)) == 1, "the split's test list is read in test_topics only"
    for mod in ("experiment_deps.py", "experiment_cli.py"):
        assert not _split_test_reads(_tree(ROOT / "navigator" / mod)), mod


def test_no_other_module_reads_split_test():
    # topics/loader.py: only load_split (builds Split from split.json) and allowed_topic_set (REFUSES test topics)
    # may touch the test list; any other function of the file is checked like every other module (decisions.md)
    for f in sorted((ROOT / "navigator").rglob("*.py")):
        rel = f.relative_to(ROOT / "navigator").as_posix()
        if rel in ALLOWED_SPLIT_READERS:
            continue
        tree = _tree(f)
        if rel == "topics/loader.py":
            allowed = {id(x) for fn in tree.body if isinstance(fn, ast.FunctionDef)
                       and fn.name in LOADER_SPLIT_FUNCTIONS for x in _split_test_reads(fn)}
            bad = [x for x in _split_test_reads(tree) if id(x) not in allowed]
            assert allowed and not bad, f"{rel} reads the test split outside {LOADER_SPLIT_FUNCTIONS}"
            continue
        assert not _split_test_reads(tree), f"{rel} reads the test split"
        if rel not in REVIEWED_DYNAMIC:
            assert not _dynamic_reads(tree), f"{rel} uses computed attribute access: review it, then list it"


@pytest.mark.parametrize("src", ['s.test', 's["test"]', 'getattr(s, "test")', 'getattr(s, "test", [])',
                                 's.get("test")', 'd.get("test", [])',
                                 'd.pop("test")', 'd.setdefault("test", [])', 'd.get(key="test")',
                                 'operator.attrgetter("test")(s)', 'attrgetter("test")(s)'])
def test_static_test_catches_getattr_and_dict_access(src, tmp_path):
    f = tmp_path / "mod.py"
    f.write_text(f"def f(s, d):\n    return {src}\n")
    assert len(_split_test_reads(_tree(f))) == 1, src
    f.write_text("def f(s, d):\n    return s.dev, d['dev'], getattr(s, 'dry'), d.get('dev')\n")
    assert not _split_test_reads(_tree(f))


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
    "frozen_json_missing": (lambda env, d, mp, tmp: freeze.FROZEN_PATH.unlink(), ex.MissingInput),
    "judge_not_frozen": (lambda env, d, mp, tmp: _edit_frozen(prompt_sha256="0" * 64),
                         (FrozenMismatch, "judge prompt file changed")),
    "judge_contract_mismatch": (lambda env, d, mp, tmp: _edit_frozen(model="another-model"),
                                (FrozenMismatch, "differs from frozen")),
    "dirty_tree": (lambda env, d, mp, tmp: mp.setattr(ex, "git_head", _raise(ex.DirtyTree("navigator/x.py"))),
                   ex.DirtyTree),
    "frozen_round_missing": (lambda env, d, mp, tmp: (env / "frozen_round.json").unlink(), ex.MissingInput),
    "frozen_state_hash_mismatch": (lambda env, d, mp, tmp: (env / "states/round-0/C.yaml").write_text("x: 1\n"),
                                   FrozenStateMismatch),
    "lessons_empty": (lambda env, d, mp, tmp: [(_snapshot.DEV_SEED / n).unlink() for n in ("lessons.jsonl",
                                                                                         "MANIFEST.json")],
                      EmptyLessonsStore),
    "cap_missing": (lambda env, d, mp, tmp: setattr(d, "spend", SpendTracker(Budgets(per_run_usd=1, per_round_usd=2,
                                                                                     total_usd=float("inf")))),
                    SpendCapMissing),
    "lock_held": (lambda env, d, mp, tmp: _lock_held(env, d), LoopLocked),
    "guards_fail": (lambda env, d, mp, tmp: setattr(d, "guard_error", LeakDetected("quiz leaked")), LeakDetected),
}


def _edit_frozen(**kw):
    rec = json.loads(freeze.FROZEN_PATH.read_text())
    freeze.FROZEN_PATH.write_text(json.dumps({**rec, **kw}))


def _raise(e):
    def fn(*a, **k):
        raise e
    return fn


def _write(p: Path, text: str) -> Path:
    p.write_text(text)
    return p


@pytest.mark.parametrize("case", sorted(PRECONDITIONS))
def test_preconditions_fail_closed_each(env, monkeypatch, tmp_path, case):
    deps = FakeDeps()
    breaker, err = PRECONDITIONS[case]
    breaker(env, deps, monkeypatch, tmp_path)
    err, match = err if isinstance(err, tuple) else (err, None)
    with pytest.raises(err, match=match):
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


def test_pool_built_before_any_system_runs(env):
    deps = FakeDeps()
    run(deps, env)
    first_run = next(i for i, c in enumerate(deps.calls) if c[0] == "run")
    assert max(i for i, c in enumerate(deps.calls) if c[0] == "pool") < first_run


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
    assert rec["other_topic"]["n_gaps"] == 3
    assert len(per_topic) == 4 * 3 + 2 and per_topic[-1] == ("score", topics[0], 1)


def test_null_other_topic_skips_a_topic_whose_a_seed0_had_no_gaps(env):
    topics = list(SPLIT.test)
    deps = FakeDeps()
    deps.n_gaps = {("A", topics[1], 0): 0, ("A", topics[2], 0): 0}
    run(deps, env)
    rec = json.loads((env / f"test_eval/nulls/{topics[0]}.json").read_text())
    assert rec["other_topic_source"] == {"topic": topics[3], "system": "A", "seed": 0}
    assert rec["other_topic"]["n_gaps"] == 3 and len(rec["gaps"]["other_topic"]) == 3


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
                              run_phase1=fr.run_phase1, run_S=fr.run_S, image_id=lambda: "sha256:fake-image")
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


class FakePast:
    def __init__(self):
        self.calls = []

    def search(self, query, limit=20, stage=None):
        self.calls.append((query, limit))
        return [Paper(id=f"past-{i}", title=f"graph neural networks {i}", abstract="message passing graphs",
                      published="2024-01-01", source="arxiv") for i in range(3)]


class FakePoolSources:
    def __init__(self):
        from navigator.search.sources import Window
        self.calls, self.sources, self.window = [], [type("ArxivSource", (), {})()], Window(ge=CFG.T,
                                                                                            le=CFG.scoring_date)

    def build(self, topic, key_terms):
        self.calls.append((topic, key_terms))
        return [Paper(id=f"f{i}", title="t", abstract="a", published="2025-09-01", source="arxiv") for i in range(21)]


def _real_with(env, fr):
    from navigator.experiment_deps import RealExperimentDeps
    from navigator.systems.factory import Agent
    tr = SpendTracker(CFG.budgets)
    agent = Agent(LLM(CFG.agent, tracker=tr, transport=JudgeTransport()), None, tr)
    return RealExperimentDeps(CFG, env, agent=agent, judge_llm=LLM(CFG.judge, tracker=tr, transport=JudgeTransport()),
                              past_search=FakePast(), future_pool=FakePoolSources(), run_phase1=fr.run_phase1,
                              run_S=fr.run_S)


def test_pool_independent_of_system_a_output(env):
    t = SPLIT.test[0]
    state = ex.load_frozen_state(env)
    d1, d2 = _real_with(env, FakeRunners()), _real_with(env, FakeRunners())
    pool0, meta0 = d1.build_pool(t)  # nothing has run: the pool needs no system output
    d1.run_system("A", t, topic_area(t), 0, state)
    p1, m1 = d1.build_pool(t)
    (d2.arc_dir("A", t, 0) / "result.json").write_text("{}")  # a different (even broken) A output
    p2, m2 = d2.build_pool(t)
    assert p1 == p2 == pool0 and m1 == m2 == meta0
    assert d1.past.calls == [(topic_area(t), 100)] * 2 and d2.past.calls == [(topic_area(t), 100)]


def test_pool_helper_shared_with_dev_loop(env, monkeypatch, tmp_path):
    from navigator.loop.deps import RealDeps
    from navigator.scoring import future_pool
    seen = []
    real = future_pool.topic_pool

    def spy(future, past, area):
        seen.append(area)
        return real(future, past, area)
    monkeypatch.setattr(future_pool, "topic_pool", spy)
    dev = SPLIT.dev[0]
    loop = RealDeps(CFG, tmp_path / "loop", dry_run=False, topics=[dev], agent=None, judge_llm=None,
                    past_search=FakePast(), future_pool=FakePoolSources(), noise_path=tmp_path / "n")
    loop._pool(dev)
    _real_with(env, FakeRunners()).build_pool(SPLIT.test[0])
    assert seen == [topic_area(dev), topic_area(SPLIT.test[0])]


def test_pool_file_records_queries_cap_window(env, monkeypatch):
    from navigator.experiment_deps import RealExperimentDeps
    deps = FakeDeps()
    real = _real_with(env, FakeRunners())
    monkeypatch.setattr(deps, "build_pool", real.build_pool)
    run(deps, env)
    t = SPLIT.test[0]
    rec = json.loads((env / f"test_eval/pools/{t}.json").read_text())
    assert rec["queries"][0] == topic_area(t) and rec["queries"][1:] == rec["key_terms"] and rec["key_terms"]
    assert rec["cap"] == 500 and rec["window"] == {"ge": CFG.T.isoformat(), "le": CFG.scoring_date.isoformat()}
    assert rec["sources"] == ["ArxivSource"] and rec["size"] == 21 == len(rec["papers"])
    assert rec["past_limit"] == 100


def test_specificity_skips_excluded_pools(real, monkeypatch):
    from navigator.scoring import metrics
    deps, _, _ = real
    seen = {}
    t, small, big = SPLIT.test[:3]
    monkeypatch.setattr(metrics, "score_system", lambda g, p, llm, **kw: {t: Scores(n_gaps=1, n_failed=0)})
    monkeypatch.setattr(metrics, "false_gap_rate", lambda *a, **kw: 0.0)
    monkeypatch.setattr(metrics, "specificity", lambda gaps, pools, llm, **kw: seen.setdefault("pools", pools) and 1.0)
    pool = lambda n: [Paper(id=f"p{i}", title="t", abstract="a", published="2025-09-01", source="x") for i in range(n)]
    deps.score(t, [Gap(text="g", rank=1)], {t: pool(25), small: pool(19), big: pool(20)})
    assert set(seen["pools"]) == {big}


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
    assert p1["arc_image_id"] == "sha256:fake-image"
    (_snapshot.DEV_SEED / "more.jsonl").write_text("{}\n")  # a stray file is not part of the store (B2, final M2)
    assert deps.protocol()["lessons_sha256"] == p1["lessons_sha256"]
    write_store(_snapshot.DEV_SEED, json.dumps({"lesson": "another"}) + "\n")  # another frozen store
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



# ---------------- attempts log (I-2) ----------------

def _log_rows():
    f = ex.ATTEMPTS_LOG
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def test_guard_results_recorded_in_attempts_log(env, monkeypatch):
    # Task 17b: the report prints the guard details from this row instead of re-running the (spending) guards
    from navigator.guards.models import GuardResult
    deps = FakeDeps()
    res = [GuardResult(passed=True, details=["control: 9/10 pre-T papers found (min required 8)"])]
    monkeypatch.setattr(deps, "guards", lambda: res)
    run(deps, env)
    rows = [r for r in _log_rows() if r["event"] == "guards"]
    assert len(rows) == 1 and rows[0]["guards"] == [r.model_dump() for r in res]
    assert rows[0]["frozen_state_sha256"] and rows[0]["protocol_hash"]
    events = [r["event"] for r in _log_rows()]
    assert events.index("start") < events.index("guards") < events.index("unit_start")


def test_real_guards_return_the_guard_results(env, monkeypatch):
    import navigator.guards as g
    monkeypatch.setattr(g, "require_guards", lambda search, llm, cfg: ["r"])
    assert _real_with(env, FakeRunners()).guards() == ["r"]


def test_attempts_log_written_before_any_spend(env):
    deps = FakeDeps()
    seen = {}
    deps.on_guards = lambda d: seen.update(rows=_log_rows(), spent=d.spend.total)
    run(deps, env)
    start = seen["rows"][-1]
    assert seen["spent"] == 0 and start["event"] == "start"
    for k in ("timestamp", "pid", "runs_dir", "frozen_state_sha256", "protocol_hash", "git_head"):
        assert start[k] not in (None, ""), k
    assert start["runs_dir"] == str(env) and start["git_head"] == "h1"
    rows = _log_rows()
    events = [r["event"] for r in rows]
    assert events[0] == "start" and events[-1] == "done"
    assert events.count("unit_start") == events.count("unit_finish") == 2 * N_UNITS + 10 + 10
    u = next(r for r in rows if r["event"] == "unit_start")
    assert {u["kind"], u["topic"], u["seed"], u["system"]} and u["git_head"] == "h1"


def test_second_run_refused_even_with_deleted_test_eval_dir(env):
    import shutil
    run(FakeDeps(), env)
    shutil.rmtree(env / "test_eval")
    deps = FakeDeps()
    with pytest.raises(ex.TestEvalAlreadyRun, match="attempts log"):
        run(deps, env)
    assert deps.calls == [] and not (env / "test_eval" / "protocol.json").exists()


def test_second_run_refused_with_different_runs_dir(env, tmp_path):
    import shutil
    run(FakeDeps(), env)
    other = tmp_path / "elsewhere"
    shutil.copytree(env, other, ignore=shutil.ignore_patterns("test_eval"))
    deps = FakeDeps()
    with pytest.raises(ex.TestEvalAlreadyRun):
        run(deps, other)
    assert deps.calls == []


def test_finished_unit_with_missing_file_raises(env):
    deps = FakeDeps()
    deps.guard_error = None
    deps0 = FakeDeps(fail_on_call=5)
    with pytest.raises(RuntimeError):
        run(deps0, env)
    t = SPLIT.test[0]
    (env / f"test_eval/gaps/A/{t}/seed0.json").unlink()  # a finished unit's file deleted: a re-roll attempt
    deps.retrieved = dict(deps0.retrieved)
    with pytest.raises(ex.UnitFileMissing):
        run(deps, env)
    assert ("run", "A", t, 0) not in deps.calls
    miss = [r for r in _log_rows() if r["event"] == "unit_file_missing"]  # the report flags it (Task 17b I-3)
    assert len(miss) == 1 and miss[0]["key"] == f"gaps/A/{t}/0" and miss[0]["protocol_hash"]


def test_crashed_unit_may_be_rerun(env):
    deps0 = FakeDeps(fail_on_call=5)
    with pytest.raises(RuntimeError):
        run(deps0, env)
    rows = _log_rows()
    crashed = [r for r in rows if r["event"] == "unit_start"][-1]
    assert not [r for r in rows if r["event"] == "unit_finish" and r["key"] == crashed["key"]]
    deps = FakeDeps()
    deps.retrieved = dict(deps0.retrieved)
    assert run(deps, env).done is not None
    assert ("run", crashed["system"], crashed["topic"], crashed["seed"]) in deps.calls


def test_attempts_log_is_append_only_fsynced(env, monkeypatch):
    ex.ATTEMPTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    prior = json.dumps({"event": "start", "frozen_state_sha256": "another-state"}) + "\n"
    ex.ATTEMPTS_LOG.write_text(prior)
    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd))[1])
    run(FakeDeps(), env)
    assert ex.ATTEMPTS_LOG.read_text().startswith(prior)
    assert len(synced) >= len(_log_rows()) - 1


def test_budget_stop_logged(env):
    deps = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=5, total_usd=5), unit_cost=1.0)
    run(deps, env)
    stop = [r for r in _log_rows() if r["event"] == "budget_stop"]
    assert len(stop) == 1 and stop[0]["scope"] == "total"


def test_attempts_log_path_is_fixed_under_repo_runs():
    from navigator.systems.factory import ROOT as REPO
    assert ex.REPO_ATTEMPTS_LOG == REPO / "runs" / "experiment_attempts.jsonl"


# ---------------- code version (I-3) ----------------

def _git(cwd, *a):
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd=cwd, check=True,
                   capture_output=True)


def test_dirty_tree_refused(tmp_path):
    repo = tmp_path / "repo"
    (repo / "navigator").mkdir(parents=True)
    (repo / "navigator" / "x.py").write_text("A = 1\n")
    (repo / "notes.txt").write_text("n\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    head = ex.checked_git_head(repo)
    assert len(head) == 40
    (repo / "notes.txt").write_text("outside the checked paths\n")
    assert ex.checked_git_head(repo) == head
    (repo / "navigator" / "x.py").write_text("A = 2\n")
    with pytest.raises(ex.DirtyTree, match="navigator/x.py"):
        ex.checked_git_head(repo)
    (repo / "navigator" / "x.py").write_text("A = 1\n")
    (repo / "tests").mkdir()
    (repo / "tests" / "new.py").write_text("")  # untracked counts as dirty
    with pytest.raises(ex.DirtyTree):
        ex.checked_git_head(repo)


def test_git_unavailable_fails_closed(tmp_path):
    with pytest.raises(ex.GitUnavailable):
        ex.checked_git_head(tmp_path, git=str(tmp_path / "no-such-git"))
    with pytest.raises(ex.GitUnavailable):
        ex.checked_git_head(tmp_path)  # not a repository


def test_head_change_refuses_resume(env):
    deps = FakeDeps(fail_on_call=3)
    with pytest.raises(RuntimeError):
        run(deps, env)
    assert json.loads((env / "test_eval/protocol.json").read_text())["git_head"] == "h1"
    HEAD["sha"] = "h2"
    deps2 = FakeDeps()
    with pytest.raises(ProtocolChanged, match="git_head"):
        run(deps2, env)
    assert deps2.calls == []


def test_source_file_hash_in_protocol(env):
    deps = FakeDeps()
    deps.guard_error = LeakDetected("stop")
    with pytest.raises(LeakDetected):
        run(deps, env)
    src = json.loads((env / "test_eval/protocol.json").read_text())["source_sha256"]
    want = {"scoring/metrics.py", "scoring/future_pool.py", "scoring/null_baselines.py", "scoring/judge.py",
            "scoring/matcher.py", "systems/arc_runner.py", "systems/single_prompt.py", "experiment.py",
            "experiment_deps.py", "search/timesplit.py"}
    assert set(src) == {f"navigator/{w}" for w in want}
    import hashlib
    for rel, sha in src.items():
        assert sha == hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), rel


@pytest.mark.parametrize("src", ['getattr(s, name)', 'getattr(s, "te" + "st")', '[v for v in vars(s).values()]',
                                 'list(s.__dict__)'])
def test_B5_static_test_flags_computed_access(src, tmp_path):
    f = tmp_path / "mod.py"
    f.write_text(f"def f(s, name):\n    return {src}\n")
    assert len(_dynamic_reads(_tree(f))) == 1, src
    f.write_text("def f(s):\n    return getattr(s, 'dev'), s.dev\n")
    assert not _dynamic_reads(_tree(f))


# ---------------- Task 21 Group B ----------------

def test_B5_head_change_before_done_raises_protocol_changed_no_done(env):
    from navigator.loop.state import ProtocolChanged
    deps = FakeDeps()
    orig = deps.score
    calls = [0]

    def score(*a):
        calls[0] += 1
        if calls[0] == 1:
            HEAD["sha"] = "h2"  # a commit lands while the experiment runs
        return orig(*a)
    deps.score = score
    with pytest.raises(ProtocolChanged, match="HEAD"):
        run(deps, env)
    assert not (env / "test_eval" / "DONE.json").exists()
    rows = [json.loads(x) for x in ex.ATTEMPTS_LOG.read_text().splitlines()]
    assert rows[-1]["event"] == "protocol_changed" and not any(r["event"] == "done" for r in rows)


def test_B5_source_or_dirty_tree_change_before_done_raises(env, monkeypatch):
    from navigator.loop.state import ProtocolChanged
    real_sha = ex._sha
    deps = FakeDeps()
    orig = deps.score

    def score(*a):  # from the first scoring call on, arc_runner.py reads differently
        monkeypatch.setattr(ex, "_sha", lambda p: "changed" if str(p).endswith("arc_runner.py") else real_sha(p))
        return orig(*a)
    deps.score = score
    with pytest.raises(ProtocolChanged, match="arc_runner.py"):
        run(deps, env)
    assert not (env / "test_eval" / "DONE.json").exists()
    monkeypatch.setattr(ex, "_sha", real_sha)

    def dirty():
        raise ex.DirtyTree("M navigator/x.py")
    monkeypatch.setattr(ex, "git_head", dirty)
    c = ex._Ctx(deps, env / "test_eval", "ph", {"git_head": "h1", "source_sha256": {}}, None, [], [], [], {}, set())
    with pytest.raises(ProtocolChanged, match="DirtyTree"):
        ex._reverify(c)


def test_B5_repair_attempts_log_truncates_only_torn_last_line(tmp_path, capsys):
    f = tmp_path / "log.jsonl"
    f.write_text('{"event": "start"}\n{"event": "unit_start"}\n{"event": "unit_fin')
    assert ex.repair_attempts_log(f) == '{"event": "unit_fin'
    assert f.read_text() == '{"event": "start"}\n{"event": "unit_start"}\n'
    assert "unit_fin" in capsys.readouterr().out  # printed before truncating
    assert ex.repair_attempts_log(f) is None and f.read_text().count("\n") == 2  # nothing more to repair
    f.write_text('{"event": "start"}\nnot json\n{"event": "x"}\n{"torn')
    before = f.read_bytes()
    with pytest.raises(ValueError, match="line 2"):
        ex.repair_attempts_log(f)
    assert f.read_bytes() == before


def test_B5_cli_repair_attempts_log(tmp_path, monkeypatch, capsys):
    from navigator import experiment_cli
    f = tmp_path / "log.jsonl"
    f.write_text('{"event": "start"}\n{"ev')
    monkeypatch.setattr(ex, "ATTEMPTS_LOG", f)
    monkeypatch.setattr(experiment_cli, "_make_deps", lambda *a: pytest.fail("repair runs nothing"))
    assert experiment_cli.main(["--repair-attempts-log"]) == 0 and f.read_text() == '{"event": "start"}\n'
    f.write_text('bad\n{"event": "start"}\n')
    assert experiment_cli.main(["--repair-attempts-log"]) == 2


def test_B6_git_helpers_ignore_git_dir_and_work_tree(tmp_path, monkeypatch):
    import subprocess
    from navigator import report

    def mk(name, msg):
        r = tmp_path / name
        r.mkdir()
        for a in (["init", "-q"], ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "--allow-empty",
                                   "-m", msg]):
            subprocess.run(["git", "-C", str(r), *a], check=True, capture_output=True)
        return r, subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True,
                                 text=True).stdout.strip()
    (a, ha), (b, hb) = mk("a", "a"), mk("b", "b")
    monkeypatch.setenv("GIT_DIR", str(b / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(b))
    assert ex.checked_git_head(a) == ha != hb
    assert report._git(a, "rev-parse", "HEAD") == (0, ha)


# ---------------- final review I2, M2, M3 ----------------

def _git_repo(tmp_path):
    import subprocess
    r = tmp_path / "repo"
    (r / "vendor/AutoResearchClaw").mkdir(parents=True)
    (r / "vendor/AutoResearchClaw/runner.py").write_text("x = 1\n")
    (r / "docker").mkdir()
    (r / "docker/arc.Dockerfile").write_text("FROM python\n")
    (r / ".dockerignore").write_text(".env\n")
    for a in (["init", "-q"], ["add", "-A"], ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(r), *a], check=True, capture_output=True)
    return r


@pytest.mark.parametrize("path", ["vendor/AutoResearchClaw/runner.py", "docker/arc.Dockerfile", ".dockerignore"])
def test_I2_dirty_vendor_docker_or_dockerignore_refused(path, tmp_path):
    r = _git_repo(tmp_path)
    head = ex.checked_git_head(r)
    (r / path).write_text((r / path).read_text() + "# edited during the experiment\n")
    with pytest.raises(ex.DirtyTree, match=path.split("/")[0]):
        ex.checked_git_head(r)
    assert head


def test_I2_arc_image_id_fails_closed_and_is_in_protocol():
    from types import SimpleNamespace
    from navigator.isolation.container import ImageUnavailable, arc_image_id
    ok = lambda *a: SimpleNamespace(returncode=0, stdout="sha256:abc\n", stderr="")  # noqa: E731
    assert arc_image_id(ok) == "sha256:abc"
    for bad in (lambda *a: SimpleNamespace(returncode=1, stdout="", stderr="No such image"),
                lambda *a: SimpleNamespace(returncode=0, stdout="", stderr="")):
        with pytest.raises(ImageUnavailable):
            arc_image_id(bad, sleep=lambda s: None)

    def no_docker(*a):
        raise FileNotFoundError("docker")
    with pytest.raises(ImageUnavailable):
        arc_image_id(no_docker)


def test_I2_rebuilt_image_changes_protocol(real):
    deps, _, _ = real
    p1 = deps.protocol()
    deps._image_id = lambda: "sha256:rebuilt"
    assert deps.protocol()["arc_image_id"] != p1["arc_image_id"]


def test_M3_order_message_does_not_claim_pools_use_A():
    with pytest.raises(ValueError) as e:
        ex._order(("B", "C"), CFG.seeds, CFG)
    assert "system-independent" in str(e.value) and "pools use A" not in str(e.value)
