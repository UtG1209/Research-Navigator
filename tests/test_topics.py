import json
import re
import shutil
from pathlib import Path

import pytest

from navigator.topics import loader
from navigator.topics.loader import SplitChanged, assert_split_frozen, load_split, load_topics, topic_area

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "scripts" / "topics_raw"
TOPICS = ROOT / "navigator" / "topics"


def test_25_topics_unique_ids_and_areas():
    t = load_topics()
    assert len(t) == 25
    assert len({x.id for x in t}) == 25 and len({x.area for x in t}) == 25
    assert all(x.area.strip() for x in t)


def test_split_is_10_10_5_disjoint_and_covers_all():
    s = load_split()
    assert (len(s.dev), len(s.test), len(s.dry)) == (10, 10, 5)
    assert len(set(s.dev) | set(s.test) | set(s.dry)) == 25
    assert set(s.dev) | set(s.test) | set(s.dry) == {x.id for x in load_topics()}


def test_split_deterministic_from_seed():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_topics", ROOT / "scripts" / "build_topics.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    recorded = json.loads((TOPICS / "split.json").read_text())
    rebuilt = bt.make_split(bt.read_topics(), recorded["seed"], recorded["adjustments"])
    assert {k: recorded[k] for k in ("dev", "test", "dry")} == rebuilt
    assert bt.make_split(bt.read_topics(), recorded["seed"] + 1) != rebuilt


def test_split_spreads_groups():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_topics", ROOT / "scripts" / "build_topics.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    s = load_split()
    for g, ids in bt.GROUPS.items():
        assert len(ids) >= 4 and (set(ids) & set(s.dev)) and (set(ids) & set(s.test)), g


def test_agent_text_is_area_only():
    for t in load_topics():
        assert topic_area(t.id) == t.area
    raw = (TOPICS / "topics.json").read_text()
    norm = lambda s: re.sub(r"\s+", " ", s).lower()
    for q in re.findall(r"- id: ML\d+\n  topic: (.*?)\n  domains:", (RAW / "topics.yaml").read_text(), re.S):
        assert norm(q) not in norm(raw)
    for p in RAW.glob("ML*.yaml"):
        syn = re.search(r"synthesis: \|\n((?:  .*\n|\n)+)", p.read_text()).group(1)
        assert norm(syn)[:80] not in norm(raw)
    assert set(json.loads(raw)[0]) == {"id", "area"}
    with pytest.raises(KeyError):
        topic_area("ML99")


def test_split_lock_detects_change(tmp_path, monkeypatch):
    assert_split_frozen()
    for n in ("split.json", "split.lock"):
        shutil.copy(TOPICS / n, tmp_path / n)
    monkeypatch.setattr(loader, "SPLIT_PATH", tmp_path / "split.json")
    monkeypatch.setattr(loader, "LOCK_PATH", tmp_path / "split.lock")
    assert_split_frozen()
    d = json.loads((tmp_path / "split.json").read_text())
    d["dev"][0], d["test"][0] = d["test"][0], d["dev"][0]
    (tmp_path / "split.json").write_text(json.dumps(d))
    with pytest.raises(SplitChanged):
        assert_split_frozen()


def test_no_area_name_contains_year_after_T_or_later_than_2025_text():
    for t in load_topics():
        assert not re.search(r"\b(20(2[5-9]|[3-9]\d)|2[1-9]\d\d)\b", t.area), t.area
        assert "2025" not in t.area and "2026" not in t.area


def test_no_area_name_matches_a_known_later_title():
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    titles = [norm(x["title"]) for x in json.loads((ROOT / "navigator/guards/known_later.json").read_text())]
    for t in load_topics():
        a = norm(t.area)
        assert not any(ti in a or a in ti for ti in titles), t.area


def test_area_names_have_no_comparison_framing():
    banned = r"\bvs\.?\b|\bversus\b|compar|benchmark|evaluat|effect of|impact of|synthetic|trade-?off|robustness"
    for t in load_topics():
        assert not re.search(banned, t.area, re.I), t.area


def test_area_names_3_to_8_words():
    for t in load_topics():
        assert 3 <= len(t.area.split()) <= 8, t.area


def test_no_area_lists_multiple_methods():
    # Heuristic: no comma, slash, parenthesis, " and ", " or " or "+" at all. Misses a single method name
    # that is itself a comparison-free list-like phrase, and anything a human would only spot by meaning.
    for t in load_topics():
        assert not re.search(r"[,/()+]|\band\b|\bor\b", t.area, re.I), t.area


def test_topics_lock_detects_change(tmp_path, monkeypatch):
    assert loader.assert_topics_frozen() is None
    for n in ("topics.json", "topics.lock"):
        shutil.copy(TOPICS / n, tmp_path / n)
    monkeypatch.setattr(loader, "TOPICS_PATH", tmp_path / "topics.json")
    monkeypatch.setattr(loader, "TOPICS_LOCK_PATH", tmp_path / "topics.lock")
    loader.assert_topics_frozen()
    (tmp_path / "topics.json").write_text((tmp_path / "topics.json").read_text().replace("Learning", "Lerning", 1))
    with pytest.raises(loader.TopicsChanged):
        loader.assert_topics_frozen()


def test_adjustments_are_recorded_and_applied():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_topics", ROOT / "scripts" / "build_topics.py")
    bt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bt)
    rec = json.loads((TOPICS / "split.json").read_text())
    assert rec["adjustments"] and all(a["swap"] and a["reason"] for a in rec["adjustments"])
    plain = bt.make_split(bt.read_topics(), rec["seed"])
    assert plain != {k: rec[k] for k in ("dev", "test", "dry")}  # the adjustment changed something
    a, b = rec["adjustments"][0]["swap"]
    s = load_split()
    assert (a in plain["dev"] and a in s.test) and (b in plain["test"] and b in s.dev)


def test_no_exact_same_subject_in_dev_and_test():
    related = [("ML12", "ML05")]  # hand-written near-duplicate subjects; keep each pair on one side
    s = load_split()
    for a, b in related:
        assert not (a in s.dev and b in s.test) and not (a in s.test and b in s.dev), (a, b)


def test_allowed_topic_set_never_contains_test_topics():
    from navigator.topics.loader import allowed_topic_set
    sp = load_split()
    assert allowed_topic_set(False) == frozenset(sp.dev)
    assert allowed_topic_set(True) == frozenset(sp.dev) | frozenset(sp.dry)
    for dry in (False, True):
        assert not allowed_topic_set(dry) & set(sp.test)


# ---------------- final review M5: propose_key_papers is dry and offline by default ----------------

def _propose_mod(monkeypatch, tmp_path):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("propose_key_papers", root / "scripts/propose_key_papers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = []
    monkeypatch.setattr(mod, "_get", lambda *a, **k: net.append(a) or (_ for _ in ()).throw(AssertionError("net")))
    out = tmp_path / "key_papers.json"
    out.write_text((root / "navigator/topics/key_papers.json").read_text())
    monkeypatch.setattr(mod, "OUT", out)
    return mod, net, out


def test_M5_propose_key_papers_default_is_offline_and_writes_nothing(monkeypatch, tmp_path, capsys):
    import pytest as _pt
    mod, net, out = _propose_mod(monkeypatch, tmp_path)
    before = out.read_bytes()
    with _pt.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0 and net == []
    assert mod.main([]) == 0 and net == [] and out.read_bytes() == before
    assert "nothing written" in capsys.readouterr().out


def test_M5_propose_key_papers_write_needs_flag(monkeypatch, tmp_path):
    import json as _j
    mod, net, out = _propose_mod(monkeypatch, tmp_path)
    out.write_text("{}")
    assert mod.main(["--write"]) == 0 and net == []  # rebuilt from the stored raw responses, offline
    assert _j.loads(out.read_text())["status"] == "proposed"
