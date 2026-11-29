"""Task 19: the A_harvest variant, the dev_seed lessons builder, the dev baseline driver, the labeling-input export
and the CLI. Fakes only: no network, no Docker, no real LLM."""
import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import write_store
import yaml
from pydantic import ValidationError

from navigator.config.loader import Budgets, LessonsConfig, load_config
from navigator.devbaseline import lessons as ls
from navigator.isolation import snapshot as _snapshot
from navigator.llm import LLM, SpendTracker
from navigator.loop.state import LoopLocked, loop_lock
from navigator.scoring import matcher
from navigator.systems import arc_runner
from navigator.systems.arc_runner import ArcStageFailed
from navigator.topics.loader import TopicNotAllowed, load_split
from navigator.types import Gap, Paper
from tests.test_arc_runner import StubArc
from tests.test_arc_runner import run as arc_run

ROOT = Path(__file__).resolve().parents[1]
CFG = load_config(ROOT / "navigator/config/base.yaml")
SPLIT = load_split()
DEV, DRY = list(SPLIT.dev), list(SPLIT.dry)
TEST_TOPIC = sorted(set(json.loads((ROOT / "navigator/topics/split.json").read_text())["test"]))[0]
VENDOR_EVOLUTION = ROOT / "vendor/AutoResearchClaw/researchclaw/evolution.py"


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    seed = tmp_path / "real_dev_seed"
    seed.mkdir()
    monkeypatch.setattr(_snapshot, "DEV_SEED", seed)
    monkeypatch.setattr(matcher, "DEFAULT_CACHE", tmp_path / "emb.sqlite")
    ov = tmp_path / "overrides"
    ov.mkdir()
    monkeypatch.setattr(arc_runner, "OVERRIDES_DIR", ov)
    return seed


def lesson(desc, sev="error", ts="2026-11-01T00:00:00+00:00", stage=4, cat="literature", run_id="rc-1"):
    return {"stage_name": arc_runner.STAGE_NAMES[stage].lower(), "stage_num": stage, "category": cat,
            "severity": sev, "description": desc, "timestamp": ts, "run_id": run_id}


# ---------------- fakes ----------------

class JudgeT:
    def __init__(self):
        self.calls = 0

    def __call__(self, spec, system, user, seed, params):
        self.calls += 1
        ids = re.findall(r'<paper id="(c\d+)">', user)
        return json.dumps({c: i % 10 + 1 for i, c in enumerate(ids)}), 10, 10, "stop"


class Emb:
    model_key = "fake-emb"

    def embed(self, texts):
        return np.array([[b + 1 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts], dtype=float)


class FakePast:
    def __init__(self):
        self.calls = []

    def search(self, q, limit):
        self.calls.append(q)
        return []


class FakeFuture:
    def __init__(self, n):
        self.n, self.calls = n, []

    def build(self, area, terms):
        self.calls.append(area)
        h = hashlib.sha256(area.encode()).hexdigest()[:6]
        return [Paper(id=f"{h}-{i}", title=f"{area} future paper {i}", abstract=f"abstract {i}",
                      published=date(2025, 9, 1), source="x") for i in range(self.n)]


class FakeDeps:
    def __init__(self, budgets=None, pool_n=25, unit_cost=0.0, lessons=None, fail=(), proto=None, crash_on=None):
        self.cfg = CFG
        self.spend = SpendTracker(budgets or Budgets(per_run_usd=5, per_round_usd=50, total_usd=50))
        self.judge_t = JudgeT()
        self.judge_llm = LLM(CFG.judge, tracker=self.spend, transport=self.judge_t)
        self.embedder, self.future, self.past = Emb(), FakeFuture(pool_n), FakePast()
        self.calls, self.unit_cost, self.fail = [], unit_cost, set(fail)
        self.lessons = lessons or (lambda t, k: [lesson(f"{t} seed {k} stage failed")])
        self.proto, self.crash_on = proto or {"v": 1}, crash_on
        self.guard_error = None

    def guards(self):
        from navigator.guards.models import GuardResult
        self.calls.append(("guards",))
        if self.guard_error is not None:
            raise self.guard_error
        return [GuardResult(passed=True, details=["fake"])]

    def protocol(self):
        return dict(self.proto)

    def arc_commit(self):
        return "arc-sha"

    def _charge(self, tag):
        self.spend.check(tag)
        self.spend.charge(self.unit_cost)

    def run_a_harvest(self, topic, area, seed, run_dir, harvest_dir):
        self.calls.append(("harvest", topic, seed))
        self._charge("harvest")
        Path(harvest_dir).mkdir(parents=True, exist_ok=True)
        recs = self.lessons(topic, seed)
        (Path(harvest_dir) / "lessons.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        if (topic, seed) in self.fail:
            raise ArcStageFailed("stage 4 exited 1")

    def run_system(self, system, topic, area, seed, state):
        from navigator.experiment_deps import SystemOutput
        if self.crash_on is not None and len([c for c in self.calls if c[0] == "run"]) == self.crash_on:
            raise RuntimeError("crash")
        self._charge(f"{system} run")  # a unit refused by the cap is not recorded as run
        self.calls.append(("run", system, topic, seed))
        if system == "S":
            assert ("run", "A", topic, seed) in self.calls, "S ran before A"
        return SystemOutput(gaps=[Gap(text=f"{system} {topic} seed {seed} gap {i}", rank=i) for i in (1, 2)],
                            retrieved_ids=["p1"], tokens=5)


def build(deps, tmp_path, topics=None, seeds=(0,), out=None, **kw):
    out = out or (None if kw.get("dry_run") else tmp_path / "store")  # a dry build always writes under runs/dry
    return ls.build_dev_seed(deps, dev_topics=list(topics or DEV[:2]), seeds=list(seeds), out_dir=out,
                             runs_dir=tmp_path / "runs", **kw)


def store_rows(d):
    return [json.loads(x) for x in (Path(d) / "lessons.jsonl").read_text().splitlines() if x.strip()]


def _keywords(name, value=None):
    """(relative path, line) of every call in navigator/ passing keyword `name` (with constant `value` if given)."""
    out = []
    for f in sorted((ROOT / "navigator").rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, ast.Call):
                for k in n.keywords:
                    if k.arg == name and (value is None or (isinstance(k.value, ast.Constant)
                                                            and k.value.value is value)):
                        out.append((f.relative_to(ROOT / "navigator").as_posix(), n.lineno))
    return out


# ---------------- the A_harvest variant (arc_runner) ----------------

def test_harvest_variant_only_for_A_and_only_with_flag(tmp_path):
    for system in ("C",):
        stub = StubArc()
        with pytest.raises(ValueError, match="harvest"):
            arc_run(stub, tmp_path / system, system=system, harvest_lessons_into=tmp_path / "h")
        assert stub.calls == []
    stub = StubArc()
    with pytest.raises(ValueError, match="harvest_lessons_into"):
        arc_run(stub, tmp_path / "direct", system=arc_runner.HARVEST_VARIANT)
    assert stub.calls == [] and not (tmp_path / "h").exists()
    # the only production caller of the flag is the dev_seed builder's deps
    assert {f for f, _ in _keywords("harvest_lessons_into")} <= {"devbaseline/cli.py"}


def test_harvest_variant_keeps_lessons_on_and_resets_disabled(tmp_path):
    stub, h = StubArc(), tmp_path / "harvested"
    arc_run(stub, tmp_path / "hv", system="A", harvest_lessons_into=h)
    # StubArc appends one lesson per launch, as ARC does: with the reset disabled, each stage sees the earlier ones
    assert [len(c["lessons"]) for c in stub.calls] == list(range(8))
    assert len((h / "lessons.jsonl").read_text().splitlines()) == 8
    ck = json.loads((tmp_path / "hv" / "run" / "checkpoint.json").read_text())
    assert ck["system"] == arc_runner.HARVEST_VARIANT and ck["snapshot"].startswith("A__")
    plain = StubArc()
    arc_run(plain, tmp_path / "plain", system="A")
    cfg_of = lambda d: yaml.safe_load((d / "run" / json.loads((d / "run" / "checkpoint.json").read_text())  # noqa: E731
                                       ["snapshot"] / "arc_config.yaml").read_text())
    assert cfg_of(tmp_path / "hv") == cfg_of(tmp_path / "plain")  # same ARC config: only the reset differs
    with pytest.raises(ValueError, match="checkpoint"):  # a harvest dir is never resumed as plain A
        arc_run(StubArc(), tmp_path / "hv", system="A")


def test_run_phase1_default_behaviour_unchanged(tmp_path, _isolate):
    write_store(_isolate, json.dumps(lesson("dev lesson")) + "\n")  # a frozen store has its manifest (Task 21 B1)
    a = StubArc()
    arc_run(a, tmp_path / "a", system="A")
    assert all(c["lessons"] == [] for c in a.calls) and len(a.calls) == 8
    assert json.loads((tmp_path / "a" / "run" / "checkpoint.json").read_text())["system"] == "A"
    b = StubArc()
    arc_run(b, tmp_path / "b", system="C")
    assert all(len(c["lessons"]) == 1 and "dev lesson" in c["lessons"][0] for c in b.calls)
    assert not list(tmp_path.rglob("harvest*"))


# ---------------- build_dev_seed ----------------

def test_build_dev_seed_merges_dedups_and_records_provenance(tmp_path):
    def les(t, k):
        return [lesson("Stage literature_collect failed: timeout", ts=f"2026-11-0{k + 1}T00:00:00+00:00",
                       run_id=f"rc-{t}-{k}"),
                lesson(f"{t} unique warning", sev="warning", cat="pipeline", stage=5)]
    deps = FakeDeps(lessons=les)
    rep = build(deps, tmp_path, topics=DEV[:2], seeds=(0, 1))
    assert [c for c in deps.calls if c[0] == "harvest"] == [("harvest", t, k) for t in DEV[:2] for k in (0, 1)]
    assert deps.calls[0] == ("guards",)
    rows = store_rows(rep.store.parent)
    assert len(rows) == 3 and rep.n_lessons == 3
    assert all(tuple(r) == ls.LESSON_FIELDS for r in rows)  # ARC's exact record schema, nothing extra
    man = json.loads(rep.manifest.read_text())
    assert man["n_harvested"] == 8 and man["n_after_dedup"] == 3
    shared = next(i for i, r in enumerate(rows) if "timeout" in r["description"])
    assert rows[shared]["timestamp"] == "2026-11-02T00:00:00+00:00"  # the newest copy is kept
    assert sorted((p["topic"], p["seed"]) for p in man["provenance"][shared]) == [(t, k) for t in DEV[:2] for k in (0, 1)]
    assert all(p["arc_run_id"].startswith("rc-") and p["run"] for p in man["provenance"][shared])
    assert man["source_topics"] == sorted(DEV[:2]) and man["seeds"] == [0, 1]
    assert man["by_category"] == {"literature": 1, "pipeline": 2}
    assert "3 lessons" in rep.summary and DEV[0] in rep.summary


def test_build_dev_seed_caps_store_deterministically(tmp_path):
    def les(t, k):
        return [lesson(f"{t} info", sev="info", ts="2026-11-09T00:00:00+00:00"),
                lesson(f"{t} old error", ts="2026-11-01T00:00:00+00:00"),
                lesson(f"{t} new error", ts="2026-11-05T00:00:00+00:00"),
                lesson(f"{t} warning", sev="warning", ts="2026-11-08T00:00:00+00:00")]
    with pytest.raises(ValidationError):
        LessonsConfig(max_lessons=0)
    with pytest.raises(ValidationError):
        LessonsConfig(max_lessons=201)
    assert CFG.lessons.max_lessons == 50
    stores = []
    for i in (1, 2):
        deps = FakeDeps(lessons=les)
        deps.cfg = CFG.model_copy(update={"lessons": LessonsConfig(max_lessons=3)})
        rep = build(deps, tmp_path / f"r{i}", topics=DEV[:2], out=tmp_path / f"store{i}")
        stores.append(rep.store.read_bytes())
    rows = [json.loads(x) for x in stores[0].decode().splitlines()]
    assert stores[0] == stores[1]
    # highest severity first, then newest, then description: all errors before any warning, info dropped
    assert [r["description"] for r in rows] == [f"{DEV[0]} new error", f"{DEV[1]} new error", f"{DEV[0]} old error"]


def test_build_dev_seed_refuses_overwrite_nonempty(tmp_path):
    out = tmp_path / "store"
    out.mkdir()
    (out / "lessons.jsonl").write_text(json.dumps(lesson("old")) + "\n")
    deps = FakeDeps()
    with pytest.raises(ls.LessonsStoreExists):
        build(deps, tmp_path, out=out)
    assert deps.calls == [] and deps.spend.total == 0
    rep = build(FakeDeps(), tmp_path / "second")
    with pytest.raises(ls.LessonsStoreExists):  # write once: a finished store is never rebuilt
        build(FakeDeps(), tmp_path / "second", out=rep.store.parent)


def test_build_dev_seed_zero_lessons_raises_with_honest_message(tmp_path):
    deps = FakeDeps(lessons=lambda t, k: [])
    with pytest.raises(ls.NoLessonsHarvested, match="B would equal A") as e:
        build(deps, tmp_path)
    assert "option" in str(e.value).lower()
    assert [c[0] for c in deps.calls] == ["guards", "harvest", "harvest"] and not (tmp_path / "store" / "lessons.jsonl").exists()
    assert not (tmp_path / "store" / "MANIFEST.json").exists()


def test_build_dev_seed_only_dev_topics_in_provenance(tmp_path):
    for topics in ([DEV[0], TEST_TOPIC], [DRY[0]]):
        deps = FakeDeps()
        with pytest.raises(TopicNotAllowed):
            build(deps, tmp_path, topics=topics)
        assert deps.calls == []
    deps = FakeDeps(fail={(DEV[1], 0)})  # a failed stage still yields its lessons (ARC extracts them after a failure)
    rep = build(deps, tmp_path, topics=DEV[:2])
    man = json.loads(rep.manifest.read_text())
    assert {p["topic"] for prov in man["provenance"] for p in prov} <= set(DEV)
    assert man["units"][f"{DEV[1]}/seed0"]["status"] == "stage_failed"


def test_lessons_without_dev_provenance_abort():
    allowed = frozenset(DEV)
    rec = lesson("x")
    with pytest.raises(ls.LessonProvenanceError):
        ls.check_provenance([(rec, [])], allowed)
    with pytest.raises(ls.LessonProvenanceError):
        ls.check_provenance([(rec, [{"topic": TEST_TOPIC, "seed": 0, "run": "r", "arc_run_id": "a"}])], allowed)
    with pytest.raises(ls.LessonProvenanceError):
        ls.check_provenance([(rec, [{"topic": DEV[0], "seed": 0, "run": "r", "arc_run_id": "a"},
                                    {"topic": DRY[0], "seed": 0, "run": "r", "arc_run_id": "a"}])], allowed)
    ls.check_provenance([(rec, [{"topic": DEV[0], "seed": 0, "run": "r", "arc_run_id": "a"}])], allowed)


def _vendor_store(d):
    spec = importlib.util.spec_from_file_location("arc_evolution_for_test", VENDOR_EVOLUTION)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses resolve the module by name
    try:
        spec.loader.exec_module(mod)
        return mod.EvolutionStore(Path(d))
    finally:
        sys.modules.pop(spec.name, None)


def test_store_is_read_only_and_manifest_hash_matches(tmp_path):
    rep = build(FakeDeps(), tmp_path)
    assert rep.store.name == "lessons.jsonl"
    for f in (rep.store, rep.manifest):
        assert f.stat().st_mode & 0o222 == 0, f"{f.name} is writable"
    man = json.loads(rep.manifest.read_text())
    assert man["store_sha256"] == hashlib.sha256(rep.store.read_bytes()).hexdigest()
    assert man["arc_commit"] == "arc-sha" and man["config_hash"] and man["created"]
    assert _vendor_store(rep.store.parent).count() == rep.n_lessons == 2  # ARC's own reader loads every line


def test_lesson_fields_match_vendor_lessonentry():
    tree = ast.parse(VENDOR_EVOLUTION.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LessonEntry")
    assert tuple(n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)) == ls.LESSON_FIELDS


def test_dev_seed_makes_C_differ_from_A_but_A_stays_lessons_off(tmp_path, _isolate):
    rep = build(FakeDeps(), tmp_path, out=_isolate)
    assert rep.store == _isolate / "lessons.jsonl"
    a = _snapshot.snapshot_for("A", "area", 0, tmp_path / "ra")
    b = _snapshot.snapshot_for("C", "area", 0, tmp_path / "rb")
    assert list((a / "evolution").iterdir()) == []
    assert [r["description"] for r in store_rows(b / "evolution")] == [r["description"] for r in store_rows(_isolate)]
    assert not (b / "evolution" / "MANIFEST.json").exists()  # only the JSONL store reaches ARC
    ca = _snapshot.build_arc_config("A", a)
    cc = _snapshot.build_arc_config("C", b)
    assert cc.pop("navigator") == {"prompt_overrides_dir": "navigator/loop/overrides/"} and ca == cc  # lessons only
    sa, sb = StubArc(), StubArc()
    arc_run(sa, tmp_path / "A", system="A")
    arc_run(sb, tmp_path / "C", system="C")
    assert all(c["lessons"] == [] for c in sa.calls)
    assert all(len(c["lessons"]) == rep.n_lessons for c in sb.calls)


def test_lock_prevents_concurrent_runs(tmp_path):
    runs = tmp_path / "runs"
    with loop_lock(runs):
        deps = FakeDeps()
        with pytest.raises(LoopLocked):
            build(deps, tmp_path)
        assert deps.calls == []
    with loop_lock(runs / "dry"):  # a dry loop holds runs/dry; the dry builder refuses to run beside it
        with pytest.raises(LoopLocked):
            build(FakeDeps(), tmp_path, topics=DRY[:1], dry_run=True)


# ---------------- run_dev_baseline ----------------

from navigator.devbaseline import baseline as bl  # noqa: E402
from navigator.labeling import make_pairs as mp  # noqa: E402
from navigator.loop.state import ProtocolChanged  # noqa: E402
from navigator.scoring import future_pool  # noqa: E402
from navigator.scoring.judge import PROMPT_PATH  # noqa: E402
from navigator.systems.arc_runner import EmptyLessonsStore  # noqa: E402

PROMPT_SHA = hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()


@pytest.fixture
def frozen_store(_isolate):
    write_store(_isolate, json.dumps(lesson("dev lesson")) + "\n")  # a manifest that verifies (Task 21 B1)
    return _isolate


def baseline(deps, tmp_path, topics=None, seeds=(0, 1), **kw):
    return bl.run_dev_baseline(deps, dev_topics=list(topics or DEV[:2]), seeds=list(seeds), runs_dir=tmp_path / "runs",
                               **kw)


def runs_of(deps):
    return [c[1:] for c in deps.calls if c[0] == "run"]


def test_baseline_runs_a_before_s_same_seed(tmp_path, frozen_store):
    deps = FakeDeps()
    rep = baseline(deps, tmp_path)
    calls = runs_of(deps)
    assert len(calls) == 2 * 2 * 2 and rep.done is not None
    for t in DEV[:2]:
        for k in (0, 1):
            assert calls.index(("A", t, k)) < calls.index(("S", t, k))
    with pytest.raises(ValueError, match="A"):
        baseline(FakeDeps(), tmp_path / "x", systems=("S",))
    with pytest.raises(ValueError, match="C"):
        baseline(FakeDeps(), tmp_path / "y", systems=("A", "C"))


def test_baseline_needs_no_frozen_store_and_refuses_b(tmp_path):
    assert baseline(FakeDeps(), tmp_path / "a").done is not None  # A and S need no store
    deps = FakeDeps()
    with pytest.raises(ValueError, match="system B was dropped"):
        baseline(deps, tmp_path / "b", systems=("A", "B", "S"))
    assert deps.calls == []


def test_baseline_uses_shared_pool_helper(tmp_path, frozen_store, monkeypatch):
    seen, real = [], future_pool.topic_pool

    def spy(future, past, area, *a, **k):
        seen.append(area)
        return real(future, past, area, *a, **k)
    monkeypatch.setattr(future_pool, "topic_pool", spy)
    deps = FakeDeps()
    baseline(deps, tmp_path)
    areas = [bl.topic_area(t) for t in DEV[:2]]
    assert seen == areas and deps.future.calls == areas and deps.past.calls == areas
    for t in DEV[:2]:
        rec = json.loads((tmp_path / "runs" / "dev_baseline" / "pools" / f"{t}.json").read_text())
        assert rec["size"] == 25 and rec["queries"][0] == bl.topic_area(t)


def test_baseline_judge_unfrozen_only_here(tmp_path, frozen_store, monkeypatch):
    assert {f for f, _ in _keywords("require_frozen", False)} == {"devbaseline/baseline.py"}
    assert "ONLY" in bl.UNFROZEN_JUDGE_EXCEPTION
    from navigator.scoring import freeze
    monkeypatch.setattr(freeze, "FROZEN_PATH", tmp_path / "no_frozen.json")  # the judge is not frozen yet
    deps = FakeDeps()
    rep = baseline(deps, tmp_path)
    n_gaps = 2 * 2 * 2 * 2
    assert deps.judge_t.calls == n_gaps  # one array call per gap over its top-20 shortlist
    assert rep.done["judge_prompt_sha256"] == PROMPT_SHA and rep.done["judge_prompt_version"]
    rec = json.loads((tmp_path / "runs" / "dev_baseline" / "scores" / "A" / DEV[0] / "seed0.json").read_text())
    assert rec["prompt_sha256"] == PROMPT_SHA and len(rec["scores"]) == 2
    assert all(len(s) == bl.K for s in rec["scores"])


def test_baseline_resumable_no_respend(tmp_path, frozen_store):
    deps = FakeDeps(crash_on=4)
    with pytest.raises(RuntimeError, match="crash"):
        baseline(deps, tmp_path)
    first = runs_of(deps)
    assert len(first) == 4
    deps2 = FakeDeps()
    rep = baseline(deps2, tmp_path)
    assert rep.done is not None
    assert sorted(first + runs_of(deps2)) == sorted((s, t, k) for s in "AS" for t in DEV[:2] for k in (0, 1))
    judged = deps2.judge_t.calls
    with pytest.raises(bl.BaselineAlreadyDone):
        baseline(FakeDeps(), tmp_path)
    assert judged == 16


def test_baseline_budget_stop_resumable(tmp_path, frozen_store):
    deps = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=1, total_usd=1), unit_cost=0.5)
    rep = baseline(deps, tmp_path)
    out = tmp_path / "runs" / "dev_baseline"
    assert rep.stop_reason == "budget" and rep.stop_scope in ("total", "per_round") and rep.done is None
    assert not (out / "DONE.json").exists()
    assert json.loads((out / "spend.json").read_text())["total_usd"] == pytest.approx(deps.spend.total)
    done_before = runs_of(deps)
    deps2 = FakeDeps(budgets=Budgets(per_run_usd=5, per_round_usd=50, total_usd=50))
    rep2 = baseline(deps2, tmp_path)
    assert rep2.done is not None and not set(runs_of(deps2)) & set(done_before)
    assert rep2.done["spend_total_usd"] >= deps.spend.total


def test_protocol_resume_refused_when_changed(tmp_path, frozen_store):
    deps = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=1, total_usd=1), unit_cost=0.6)
    assert baseline(deps, tmp_path).stop_reason == "budget"
    deps2 = FakeDeps(proto={"v": 2})
    with pytest.raises(ProtocolChanged, match="v"):
        baseline(deps2, tmp_path)
    assert deps2.calls == []
    h = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=1, total_usd=1), unit_cost=0.6)
    assert build(h, tmp_path / "h", topics=DEV[:3]).stop_reason == "budget"
    h2 = FakeDeps(proto={"v": 2})
    with pytest.raises(ProtocolChanged):
        build(h2, tmp_path / "h", topics=DEV[:3])
    assert h2.calls == []


def test_baseline_lock_and_dry_topics(tmp_path, frozen_store):
    with loop_lock(tmp_path / "runs"):
        deps = FakeDeps()
        with pytest.raises(LoopLocked):
            baseline(deps, tmp_path)
        assert deps.calls == []
    for topics, dry in (([TEST_TOPIC], False), ([DRY[0]], False), ([DEV[0]], True)):
        with pytest.raises(TopicNotAllowed):
            baseline(FakeDeps(), tmp_path, topics=topics, dry_run=dry)
    rep = baseline(FakeDeps(), tmp_path, topics=DRY[:1], seeds=(0,), dry_run=True)
    assert rep.out == tmp_path / "runs" / "dry" / "dev_baseline" and rep.done["dry_run"] is True


def test_new_baseline_archives_old_dir(tmp_path, frozen_store):
    baseline(FakeDeps(), tmp_path, seeds=(0,))
    out = tmp_path / "runs" / "dev_baseline"
    old = (out / "DONE.json").read_text()
    rep = baseline(FakeDeps(), tmp_path, seeds=(0,), new_baseline=True)
    archived = [p for p in (tmp_path / "runs").iterdir() if p.name.startswith("dev_baseline.archived-")]
    assert len(archived) == 1 and (archived[0] / "DONE.json").read_text() == old  # never deleted
    assert rep.done is not None and (out / "DONE.json").exists()


# ---------------- export_labeling_inputs ----------------

def _exported(tmp_path, **kw):
    baseline(FakeDeps(), tmp_path, **kw)
    p = bl.export_labeling_inputs(tmp_path / "runs", tmp_path / "labeling_inputs.json")
    return p, json.loads(p.read_text())


def test_export_labeling_inputs_shape_matches_make_pairs(tmp_path, frozen_store):
    p, data = _exported(tmp_path)
    assert set(data["outputs"]) == {"S", "A"} == set(data["judge_scores"])
    for s in data["outputs"]:
        for t in DEV[:2]:
            assert len(data["outputs"][s][t]) == 4 == len(data["judge_scores"][s][t])  # 2 gaps x 2 seeds
    outputs, pools, scores = mp.load_labeling_inputs(p)
    pairs = mp.make_pairs(outputs, pools, scores, n=40, seed=0, salt="s", embedder=Emb())
    assert len(pairs) == 40 and {x.system for x in pairs} == {"S", "A"}
    assert {x.topic for x in pairs} <= set(DEV[:2])


def test_export_refuses_system_C_and_test_topics(tmp_path, frozen_store):
    _exported(tmp_path)
    out = tmp_path / "runs" / "dev_baseline"
    c = out / "gaps" / "C" / DEV[0]
    c.mkdir(parents=True)
    with pytest.raises(bl.LabelingInputError, match="C"):
        bl.export_labeling_inputs(tmp_path / "runs", tmp_path / "x.json")
    c.rmdir()
    (out / "gaps" / "C").rmdir()
    done = json.loads((out / "DONE.json").read_text())
    for bad in ({"topics": [*done["topics"], TEST_TOPIC]}, {"topics": [*done["topics"], DRY[0]]},
                {"systems": [*done["systems"], "C"]}, {"dry_run": True}):
        (out / "DONE.json").write_text(json.dumps({**done, **bad}))
        with pytest.raises(bl.LabelingInputError):
            bl.export_labeling_inputs(tmp_path / "runs", tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()
    with pytest.raises(bl.LabelingInputError, match="DONE"):  # a dry baseline is never exported
        bl.export_labeling_inputs(tmp_path / "runs" / "dry", tmp_path / "x.json")


def test_export_records_prompt_sha256_and_make_pairs_rejects_stale(tmp_path, frozen_store, monkeypatch, capsys):
    p, data = _exported(tmp_path)
    assert data["prompt_sha256"] == PROMPT_SHA
    mp.assert_inputs_match_prompt(data, PROMPT_PATH)
    other = tmp_path / "judge_prompt.txt"
    other.write_text(PROMPT_PATH.read_text() + "\nchanged\n")
    with pytest.raises(mp.StaleLabelingInputs):
        mp.assert_inputs_match_prompt(data, other)
    with pytest.raises(mp.StaleLabelingInputs):
        mp.assert_inputs_match_prompt({k: v for k, v in data.items() if k != "prompt_sha256"}, PROMPT_PATH)
    from navigator.labeling import cli as lcli
    monkeypatch.setattr(matcher, "SpecterEmbedder", Emb)
    monkeypatch.setattr(lcli, "PROMPT_PATH", other)
    args = ["make-pairs", "--inputs", str(p), "--out-dir", str(tmp_path / "lab_stale"), "--n", "10"]
    (tmp_path / "lab_stale").mkdir()
    assert lcli.main(args) == 2
    assert "stale" in capsys.readouterr().err and not list((tmp_path / "lab_stale").iterdir())
    monkeypatch.setattr(lcli, "PROMPT_PATH", PROMPT_PATH)
    (tmp_path / "lab").mkdir()
    assert lcli.main(["make-pairs", "--inputs", str(p), "--out-dir", str(tmp_path / "lab"), "--n", "10"]) == 0
    assert len(json.loads((tmp_path / "lab" / "pairs_blind.json").read_text())) == 10


def test_new_modules_do_not_read_test_split():
    from tests.test_experiment import ALLOWED_SPLIT_READERS, _split_test_reads
    mods = sorted((ROOT / "navigator" / "devbaseline").glob("*.py"))
    assert {m.name for m in mods} >= {"__init__.py", "lessons.py", "baseline.py"}
    for m in mods:
        assert f"devbaseline/{m.name}" not in ALLOWED_SPLIT_READERS
        assert not _split_test_reads(ast.parse(m.read_text())), f"{m.name} reads the test split"


# ---------------- CLI ----------------

from navigator.devbaseline import cli  # noqa: E402


@pytest.fixture
def cli_deps(monkeypatch):
    made = []

    def make(cfg, runs_dir, dry_run):
        d = FakeDeps(budgets=cfg.budgets)
        d.cfg, d.dry = cfg, dry_run
        made.append(d)
        return d
    monkeypatch.setattr(cli, "_make_deps", make)
    monkeypatch.setattr(cli, "_preflight", lambda cfg: None)  # real preflight tested separately
    return made


@pytest.mark.parametrize("cmd", ["build-lessons", "run-baseline"])
def test_cli_requires_confirm_live_and_caps_for_live(tmp_path, cli_deps, cmd, capsys):
    runs = ["--runs-dir", str(tmp_path / "runs")]
    for args in (["--live", "--total-cap", "5"], ["--live", "--confirm-live"], ["--live", "--confirm-live",
                 "--total-cap", "inf"], ["--live", "--confirm-live", "--total-cap", "5", "--per-run-cap", "-1"],
                 ["--live", "--confirm-live", "--total-cap", "5", "--per-run-cap", "9"], []):
        assert cli.main([cmd, *args, *runs]) == 2, args  # the dry run needs a finite cap too: it spends
    assert cli_deps == [] and not (tmp_path / "runs").exists()
    assert "refusing" in capsys.readouterr().err


def test_cli_dry_run_default_writes_only_under_dry(tmp_path, cli_deps, _isolate):
    real_seed = sorted(p.name for p in _isolate.iterdir())
    runs = tmp_path / "runs"
    assert cli.main(["build-lessons", "--total-cap", "5", "--runs-dir", str(runs)]) == 0
    assert cli_deps[0].dry is True
    assert {c[1] for c in cli_deps[0].calls if c[0] == "harvest"} == set(DRY)  # dry topics, default dry mode
    assert (runs / "dry" / "lessons" / "dev_seed" / "lessons.jsonl").exists()
    assert cli.main(["run-baseline", "--total-cap", "5", "--runs-dir", str(runs)]) == 0
    assert (runs / "dry" / "dev_baseline" / "DONE.json").exists()
    assert {c[2] for c in cli_deps[1].calls if c[0] == "run"} == set(DRY)
    assert sorted(p.name for p in runs.iterdir()) == ["dry"]  # nothing outside runs/dry
    assert sorted(p.name for p in _isolate.iterdir()) == real_seed  # the real store is untouched
    assert cli.main(["export-labeling-inputs", "--runs-dir", str(runs), "--out", str(tmp_path / "i.json")]) == 2


def test_cost_estimate_printed_before_live_run(tmp_path, cli_deps, frozen_store, capsys, monkeypatch):
    seen = []
    real = bl.run_dev_baseline

    def spy(deps, **kw):
        seen.append(capsys.readouterr().out)
        return real(deps, **kw)
    monkeypatch.setattr(cli, "run_dev_baseline", spy)
    runs = tmp_path / "runs"
    assert cli.main(["run-baseline", "--live", "--confirm-live", "--total-cap", "50", "--runs-dir", str(runs)]) == 0
    assert seen and "estimate" in seen[0].lower() and "USD" in seen[0] and "tokens" in seen[0]
    assert "30 ARC runs" in seen[0] and "30 S runs" in seen[0]  # 10 dev topics x 3 seeds, A; S
    assert {c[2] for c in cli_deps[0].calls if c[0] == "run"} == set(DEV)
    out = tmp_path / "inputs.json"
    assert cli.main(["export-labeling-inputs", "--runs-dir", str(runs), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["prompt_sha256"] == PROMPT_SHA


def test_cli_budget_stop_exit_3(tmp_path, cli_deps, frozen_store, capsys):
    runs = ["--runs-dir", str(tmp_path / "runs")]
    import navigator.devbaseline.cli as c
    orig = FakeDeps.__init__

    def costly(self, *a, **k):
        orig(self, *a, **k)
        self.unit_cost = 0.6
    FakeDeps.__init__ = costly
    try:
        assert c.main(["run-baseline", "--live", "--confirm-live", "--total-cap", "1", *runs]) == 3
    finally:
        FakeDeps.__init__ = orig
    assert "resumable" in capsys.readouterr().err


# ---------------- review fixes: guards, no experiment import, archive rules, CLI refusals ----------------

from navigator.guards.models import LeakDetected  # noqa: E402


def test_build_dev_seed_failing_guard_spends_nothing(tmp_path):
    deps = FakeDeps()
    deps.guard_error = LeakDetected("post-T quiz answered")
    with pytest.raises(LeakDetected):
        build(deps, tmp_path)
    assert deps.calls == [("guards",)] and deps.spend.total == 0
    assert not (tmp_path / "runs" / "dev_seed_harvest" / "units").exists()
    assert not (tmp_path / "store").exists()


def test_run_dev_baseline_failing_guard_spends_nothing(tmp_path, frozen_store):
    deps = FakeDeps()
    deps.guard_error = LeakDetected("search control leaked")
    with pytest.raises(LeakDetected):
        baseline(deps, tmp_path)
    out = tmp_path / "runs" / "dev_baseline"
    assert deps.calls == [("guards",)] and deps.future.calls == [] and deps.judge_t.calls == 0
    assert not (out / "pools").exists() and not (out / "gaps").exists() and not (out / "DONE.json").exists()


def test_guards_called_after_cheap_preconditions_before_first_unit(tmp_path, frozen_store):
    deps = FakeDeps()
    rep = baseline(deps, tmp_path)
    assert deps.calls[0] == ("guards",) and deps.calls.count(("guards",)) == 1 and rep.done["guards"]
    h = FakeDeps()
    r = build(h, tmp_path / "h")
    assert h.calls[0] == ("guards",) and json.loads(r.manifest.read_text())["guards"]
    d = FakeDeps()
    baseline(d, tmp_path / "dry", topics=DRY[:1], seeds=(0,), dry_run=True)  # a dry run makes real calls too
    assert d.calls[0] == ("guards",)
    # every cheap refusal comes first: no guard call (they spend LLM calls)
    nocap = FakeDeps(budgets=Budgets.model_construct(per_run_usd=float("inf"), per_round_usd=1, total_usd=1))
    from navigator.loop.state import SpendCapMissing
    with pytest.raises(SpendCapMissing):
        baseline(nocap, tmp_path / "nocap")
    changed = FakeDeps(proto={"v": 9})
    with pytest.raises(bl.BaselineAlreadyDone):  # a finished baseline is refused before any protocol work
        baseline(changed, tmp_path)
    exists = FakeDeps()
    with pytest.raises(ls.LessonsStoreExists):
        build(exists, tmp_path / "h", out=r.store.parent)
    assert nocap.calls == changed.calls == exists.calls == []


def test_dev_modules_do_not_import_experiment():
    for m in sorted((ROOT / "navigator" / "devbaseline").glob("*.py")):
        for n in ast.walk(ast.parse(m.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else \
                [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert "navigator.experiment" not in names, f"{m.name} imports navigator.experiment"


def _unfinished(tmp_path):
    deps = FakeDeps(budgets=Budgets(per_run_usd=1, per_round_usd=1, total_usd=1), unit_cost=0.6)
    assert baseline(deps, tmp_path).stop_reason == "budget"
    return tmp_path / "runs" / "dev_baseline"


def test_new_baseline_refuses_unfinished_without_flag(tmp_path, frozen_store):
    out = _unfinished(tmp_path)
    before = sorted(p.relative_to(out) for p in out.rglob("*"))
    deps = FakeDeps()
    with pytest.raises(bl.UnfinishedBaseline, match="archive-unfinished"):
        baseline(deps, tmp_path, new_baseline=True)
    assert deps.calls == [] and sorted(p.relative_to(out) for p in out.rglob("*")) == before


def test_new_baseline_archives_finished(tmp_path, frozen_store):
    baseline(FakeDeps(), tmp_path, seeds=(0,))
    rep = baseline(FakeDeps(), tmp_path, seeds=(0,), new_baseline=True)
    archived = [p for p in (tmp_path / "runs").iterdir() if p.name.startswith("dev_baseline.archived-")]
    assert len(archived) == 1 and (archived[0] / "DONE.json").exists() and rep.done is not None


def test_archive_unfinished_flag_archives_not_deletes(tmp_path, frozen_store):
    out = _unfinished(tmp_path)
    files = {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}
    rep = baseline(FakeDeps(), tmp_path, archive_unfinished=True)
    archived = [p for p in (tmp_path / "runs").iterdir() if p.name.startswith("dev_baseline.archived-")]
    assert len(archived) == 1 and rep.done is not None
    assert {p.relative_to(archived[0]): p.read_bytes() for p in archived[0].rglob("*") if p.is_file()} == files


def _refusals():
    from navigator.devbaseline.baseline import BaselineAlreadyDone, LabelingInputError, UnfinishedBaseline
    from navigator.experiment_deps import MissingInput
    from navigator.labeling.make_pairs import PromptMismatch, StaleLabelingInputs
    from navigator.loop.state import ProtocolChanged, ProtocolFileCorrupt, SpendCapMissing
    from navigator.systems.arc_runner import ShimPortInUse
    return [EmptyLessonsStore("x"), TopicNotAllowed("x"), ProtocolChanged("x"), ProtocolFileCorrupt("x"),
            LoopLocked("x"), ls.LessonProvenanceError("x"), MissingInput("x"), PromptMismatch("x"),
            UnfinishedBaseline("x"), ls.NoLessonsHarvested("x"), ls.LessonsStoreExists("x"), BaselineAlreadyDone("x"),
            LabelingInputError("x"), StaleLabelingInputs("x"), SpendCapMissing("x"), LeakDetected("x"),
            ShimPortInUse("x")]


@pytest.mark.parametrize("exc", _refusals(), ids=lambda e: type(e).__name__)
@pytest.mark.parametrize("cmd", ["build-lessons", "run-baseline", "export-labeling-inputs"])
def test_cli_refusals_exit_2_without_traceback(tmp_path, cli_deps, monkeypatch, capsys, exc, cmd):
    def boom(*a, **k):
        raise exc
    for name in ("build_dev_seed", "run_dev_baseline", "export_labeling_inputs"):
        monkeypatch.setattr(cli, name, boom)
    args = [cmd, "--runs-dir", str(tmp_path / "runs")]
    args += ["--out", str(tmp_path / "o.json")] if cmd == "export-labeling-inputs" else ["--total-cap", "5"]
    assert cli.main(args) == 2
    err = capsys.readouterr().err
    assert "refusing" in err and type(exc).__name__ in err and "Traceback" not in err


# ---------------- Task 21 Group B ----------------

def test_B1_build_writes_pending_manifest_first_then_store_then_renames(tmp_path, monkeypatch):
    order = []
    real = ls.atomic_write_text
    monkeypatch.setattr(ls, "atomic_write_text", lambda p, t: order.append(Path(p).name) or real(p, t))
    real_replace = ls.os.replace
    monkeypatch.setattr(ls.os, "replace", lambda a, b: order.append(f"rename {Path(a).name}->{Path(b).name}")
                        or real_replace(a, b))
    rep = build(FakeDeps(), tmp_path)
    tail = [x for x in order if ("MANIFEST" in x or x == "lessons.jsonl") and not x.startswith("rename .")]
    assert tail == ["MANIFEST.pending.json", "lessons.jsonl", "rename MANIFEST.pending.json->MANIFEST.json"]
    assert not (rep.store.parent / "MANIFEST.pending.json").exists()


def test_B1_crash_between_store_and_manifest_is_recoverable(tmp_path, monkeypatch, capsys):
    from navigator.devbaseline import cli
    from navigator.isolation.snapshot import LessonsStoreCorrupt, store_files
    real_replace = ls.os.replace

    def crash(a, b):
        if Path(b).name == "MANIFEST.json":
            raise KeyboardInterrupt  # the process dies after the store was written
        return real_replace(a, b)
    monkeypatch.setattr(ls.os, "replace", crash)
    with pytest.raises(KeyboardInterrupt):
        build(FakeDeps(), tmp_path)
    monkeypatch.setattr(ls.os, "replace", real_replace)
    out = tmp_path / "store"
    assert (out / "MANIFEST.pending.json").exists() and (out / "lessons.jsonl").exists()
    with pytest.raises(LessonsStoreCorrupt, match="finalize-manifest"):
        store_files(out)  # every reader refuses the unfinished store
    with pytest.raises(ls.LessonsStoreExists, match="finalize-manifest"):
        build(FakeDeps(), tmp_path)
    assert cli.main(["finalize-manifest", "--out-dir", str(out)]) == 0
    assert [f.name for f in store_files(out)] == ["lessons.jsonl"] and not (out / "MANIFEST.pending.json").exists()
    assert out.stat().st_mode & 0o222 == 0


def test_B1_finalize_refuses_when_store_sha_differs(tmp_path):
    out = tmp_path / "s"
    out.mkdir()
    (out / "lessons.jsonl").write_text('{"a": 1}\n')
    (out / "MANIFEST.pending.json").write_text(json.dumps({"lessons_file": "lessons.jsonl", "store_sha256": "0" * 64}))
    from navigator.isolation.snapshot import LessonsStoreCorrupt
    with pytest.raises(LessonsStoreCorrupt):
        ls.finalize_manifest(out)
    assert not (out / "MANIFEST.json").exists()
    from navigator.devbaseline import cli
    assert cli.main(["finalize-manifest", "--out-dir", str(out)]) == 2


def test_B2_store_directory_is_read_only(tmp_path):
    rep = build(FakeDeps(), tmp_path)
    d = rep.store.parent
    assert d.stat().st_mode & 0o222 == 0
    with pytest.raises(PermissionError):
        (d / "stray.jsonl").write_text("{}\n")


def test_B3_lesson_naming_a_non_dev_topic_area_is_refused(tmp_path):
    from navigator.topics.loader import topic_area
    leak = topic_area(TEST_TOPIC)
    deps = FakeDeps(lessons=lambda t, k: [lesson(f"compare with {leak.upper()} results")])
    with pytest.raises(ls.LessonLeak, match=TEST_TOPIC):
        build(deps, tmp_path)
    assert not (tmp_path / "store").exists() or not list((tmp_path / "store").iterdir())
    ok = FakeDeps(lessons=lambda t, k: [lesson(f"about {topic_area(DEV[0])}")])  # a dev topic of this build: fine
    assert build(ok, tmp_path / "ok").n_lessons == 1


def test_B3_infra_failure_lessons_flagged_not_dropped(tmp_path):
    deps = FakeDeps(lessons=lambda t, k: [lesson("Stage literature_collect failed: timeout"),
                                          lesson(f"{t} docker container exited 137"),
                                          lesson(f"{t} prefer narrower queries", sev="warning")])
    rep = build(deps, tmp_path)
    man = json.loads(rep.manifest.read_text())
    flagged = {f["description"] for f in man["infra_flagged"]}
    assert "Stage literature_collect failed: timeout" in flagged and any("docker" in x for x in flagged)
    assert not any("narrower" in x for x in flagged)
    assert rep.n_lessons == 5  # nothing dropped: 1 shared timeout + 2 docker + 2 query lessons


# ---------------- final review I1: the judge contract travels with the labeling inputs ----------------

def test_I1_baseline_done_scores_and_export_carry_judge_contract(tmp_path, frozen_store):
    from navigator.scoring import freeze
    p, data = _exported(tmp_path)
    want = freeze.judge_contract(CFG.judge.provider, CFG.judge.model)
    assert {k: data[k] for k in freeze.CONTRACT_FIELDS} == want
    done = json.loads((tmp_path / "runs" / "dev_baseline" / "DONE.json").read_text())
    assert {k: done[k] for k in freeze.CONTRACT_FIELDS} == want
    mp.assert_inputs_match_contract(data, PROMPT_PATH, CFG.judge.provider, CFG.judge.model)
    with pytest.raises(mp.StaleLabelingInputs, match="judge_model"):  # base.yaml's judge model changed
        mp.assert_inputs_match_contract(data, PROMPT_PATH, CFG.judge.provider, "another-model")
    stale_py = tmp_path / "judge.py"
    stale_py.write_text("# edited\n")
    with pytest.raises(mp.StaleLabelingInputs, match="judge_py_sha256"):
        mp.assert_inputs_match_contract(data, PROMPT_PATH, CFG.judge.provider, CFG.judge.model, stale_py)
    with pytest.raises(mp.StaleLabelingInputs, match="records no"):  # a legacy export
        mp.assert_inputs_match_contract({k: v for k, v in data.items() if k != "judge_py_sha256"}, PROMPT_PATH,
                                        CFG.judge.provider, CFG.judge.model)


def test_I1_export_refuses_legacy_done_without_contract(tmp_path, frozen_store):
    _exported(tmp_path)
    d = tmp_path / "runs" / "dev_baseline" / "DONE.json"
    rec = json.loads(d.read_text())
    d.chmod(0o644)
    d.write_text(json.dumps({k: v for k, v in rec.items() if k != "judge_model"}))
    with pytest.raises(bl.LabelingInputError, match="judge_model"):
        bl.export_labeling_inputs(tmp_path / "runs", tmp_path / "again.json")


def test_degraded_units_lists_gap_units_with_skipped_queries(tmp_path):
    from navigator.devbaseline.baseline import _degraded_units
    for s, deg in (("A", True), ("B", False)):
        d = tmp_path / "gaps" / s / "t1"
        d.mkdir(parents=True)
        (d / "seed0.json").write_text(json.dumps({"degraded_retrieval": deg}))
    assert _degraded_units(tmp_path, ["A", "B"], ["t1"], [0]) == ["A/t1/seed0"]


def test_cli_search_aborted_exits_3_without_a_traceback(tmp_path, cli_deps, frozen_store, capsys, monkeypatch):
    from navigator.systems.arc_runner import SearchAborted

    def boom(*a, **k):
        raise SearchAborted("stage 4 search aborted: 16 of 30 queries failed")
    monkeypatch.setattr(cli, "run_dev_baseline", boom)
    assert cli.main(["run-baseline", "--live", "--confirm-live", "--total-cap", "1",
                     "--runs-dir", str(tmp_path / "runs")]) == 3
    err = capsys.readouterr().err
    assert "not a leak" in err and "16 of 30" in err


# ---------------- Task 29: dry restrictions, absolute runs-dir, summary ----------------

def test_cli_dry_systems_and_max_topics_restrict(tmp_path, cli_deps, capsys):
    runs = tmp_path / "runs"
    assert cli.main(["run-baseline", "--total-cap", "5", "--systems", "A,S", "--max-topics", "2",
                     "--runs-dir", str(runs)]) == 0
    calls = [c for c in cli_deps[0].calls if c[0] == "run"]
    assert {c[1] for c in calls} == {"A", "S"} and {c[2] for c in calls} == set(DRY[:2]) and calls
    out = capsys.readouterr().out
    assert "system topic seed" in out and "plumbing only" in out and f"A {DRY[0]} seed0" in out
    assert cli.main(["run-baseline", "--total-cap", "5", "--systems", "A,S,B", "--max-topics", "2",
                     "--runs-dir", str(tmp_path / "runs2")]) == 2  # B was dropped (D92)


def test_cli_dry_restriction_changes_protocol_in_same_dir(tmp_path, cli_deps, capsys):
    runs = ["--runs-dir", str(tmp_path / "runs"), "--total-cap", "5"]
    (tmp_path / "runs" / "dry" / "dev_baseline").mkdir(parents=True)
    assert cli.main(["run-baseline", *runs, "--systems", "A,S", "--max-topics", "1", "--archive-unfinished"]) == 0
    assert cli.main(["run-baseline", *runs, "--systems", "A", "--max-topics", "1", "--new-baseline"]) == 0
    # the DONE one was archived by --new-baseline; without it a changed restriction on an UNFINISHED dir is refused
    out = tmp_path / "runs" / "dry" / "dev_baseline"
    (out / "DONE.json").unlink()
    capsys.readouterr()
    assert cli.main(["run-baseline", *runs, "--systems", "A,S", "--max-topics", "1"]) == 2
    assert "new runs dir" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--systems", "C,A"], ["--systems", "A,A"], ["--systems", "S"], ["--systems", "A,X"],
                                  ["--max-topics", "0"], ["--systems", "A,S", "--live", "--confirm-live"],
                                  ["--max-topics", "1", "--live", "--confirm-live"]])
def test_cli_restriction_refusals(tmp_path, cli_deps, args):
    assert cli.main(["run-baseline", "--total-cap", "5", "--runs-dir", str(tmp_path / "r"), *args]) == 2
    assert cli_deps == []


def test_runs_dir_resolved_absolute(tmp_path, cli_deps, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["run-baseline", "--total-cap", "5", "--runs-dir", "rel/runs", "--max-topics", "1",
                     "--systems", "A"]) == 0
    assert (tmp_path / "rel" / "runs" / "dry" / "dev_baseline" / "DONE.json").exists()


@pytest.mark.parametrize("modname", ["navigator.experiment_cli", "navigator.noise_cli", "navigator.loop.__main__"])
def test_other_clis_resolve_runs_dir(modname):
    import inspect
    import importlib
    src = inspect.getsource(importlib.import_module(modname).main)
    assert "a.runs_dir = a.runs_dir.resolve()" in src


def test_cli_seeds_restrict_and_refuse(tmp_path, cli_deps):
    runs = ["--total-cap", "5", "--runs-dir", str(tmp_path / "r")]
    assert cli.main(["run-baseline", *runs, "--seeds", "1", "--max-topics", "1", "--systems", "A"]) == 0
    assert {c[3] for c in cli_deps[0].calls if c[0] == "run"} == {0}
    assert cli.main(["run-baseline", *runs, "--seeds", "2,5", "--max-topics", "1", "--systems", "A,S",
                     "--archive-unfinished"]) == 0
    assert {c[3] for c in cli_deps[1].calls if c[0] == "run"} == {2, 5}
    for bad in ("0", "x", "1,1", "-1,2"):
        assert cli.main(["run-baseline", *runs, f"--seeds={bad}"]) == 2, bad
    assert cli.main(["run-baseline", "--live", "--confirm-live", "--total-cap", "5", "--seeds", "1",
                     "--runs-dir", str(tmp_path / "r2")]) == 2
    assert len(cli_deps) == 2


def test_preflight_missing_key_and_embedder_refuse_before_any_unit(tmp_path, monkeypatch, capsys):
    made = []
    monkeypatch.setattr(cli, "_make_deps", lambda cfg, r, d: made.append(FakeDeps(budgets=cfg.budgets)) or made[-1])
    runs = ["--total-cap", "5", "--runs-dir", str(tmp_path / "r"), "--max-topics", "1", "--systems", "A"]
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert cli.main(["run-baseline", *runs]) == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-not-a-real-key")

    def boom():
        raise OSError("offline")
    monkeypatch.setattr(cli, "_make_embedder", boom)
    assert cli.main(["run-baseline", *runs]) == 2
    err = capsys.readouterr().err
    assert "SPECTER" in err and "dummy-not-a-real-key" not in err
    assert made and all(d.calls == [] for d in made)  # no unit and no guard ran
    calls = []

    class E:
        def embed(self, texts):
            calls.append(texts)
    monkeypatch.setattr(cli, "_make_embedder", E)
    assert cli.main(["run-baseline", *runs]) == 0 and len(calls) == 1


def test_export_skips_b_of_a_baseline_run_before_it_was_dropped(tmp_path, frozen_store):
    import shutil
    baseline(FakeDeps(), tmp_path)
    out = tmp_path / "runs" / "dev_baseline"
    for d in ("gaps", "scores"):
        shutil.copytree(out / d / "A", out / d / "B")
    done = json.loads((out / "DONE.json").read_text())
    (out / "DONE.json").write_text(json.dumps({**done, "systems": [*done["systems"], "B"]}))
    data = json.loads(bl.export_labeling_inputs(tmp_path / "runs", tmp_path / "li.json").read_text())
    assert set(data["outputs"]) == {"S", "A"}
