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
    cp.write_text((ROOT / "navigator/config/C.yaml").read_text())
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
