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
        self.calls.append(("run", system, topic, seed))
        self._charge(f"{system} run")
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
    for system in ("B", "C"):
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
    (_isolate / "lessons.jsonl").write_text(json.dumps(lesson("dev lesson")) + "\n")
    a = StubArc()
    arc_run(a, tmp_path / "a", system="A")
    assert all(c["lessons"] == [] for c in a.calls) and len(a.calls) == 8
    assert json.loads((tmp_path / "a" / "run" / "checkpoint.json").read_text())["system"] == "A"
    b = StubArc()
    arc_run(b, tmp_path / "b", system="B")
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
    assert len(deps.calls) == 2 and not (tmp_path / "store" / "lessons.jsonl").exists()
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


def test_dev_seed_makes_B_differ_from_A_but_A_stays_lessons_off(tmp_path, _isolate):
    rep = build(FakeDeps(), tmp_path, out=_isolate)
    assert rep.store == _isolate / "lessons.jsonl"
    a = _snapshot.snapshot_for("A", "area", 0, tmp_path / "ra")
    b = _snapshot.snapshot_for("B", "area", 0, tmp_path / "rb")
    assert list((a / "evolution").iterdir()) == []
    assert [r["description"] for r in store_rows(b / "evolution")] == [r["description"] for r in store_rows(_isolate)]
    assert not (b / "evolution" / "MANIFEST.json").exists()  # only the JSONL store reaches ARC
    ca = _snapshot.build_arc_config("A", a)
    assert ca == _snapshot.build_arc_config("B", b)  # B differs from A by its lessons only
    sa, sb = StubArc(), StubArc()
    arc_run(sa, tmp_path / "A", system="A")
    arc_run(sb, tmp_path / "B", system="B")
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
