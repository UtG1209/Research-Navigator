import json
import math
import pathlib
import os
from collections import Counter
from datetime import date

import numpy as np
import pytest

from navigator.labeling import cli
from navigator.labeling.agreement import (Label, array_vs_pair_gap, binarize, cohens_kappa, count_positives,
                                          fit_threshold, validate_judge)
from navigator.labeling.make_pairs import BINS, Pair, make_pairs, write_pair_files
from navigator.scoring import judge, matcher
from navigator.scoring.freeze import FrozenMismatch, JudgeNotFrozen, assert_frozen_matches, freeze_judge
from navigator.types import Gap, Paper
from tests.test_metrics import HashEmb


@pytest.fixture(autouse=True)
def _tmp_embed_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "DEFAULT_CACHE", tmp_path / "emb.sqlite")


def L(scores, who="a"):
    return [Label(pair_id=f"p{i}", labeler=who, score=s) for i, s in enumerate(scores)]


# --- kappa ---

def test_kappa_perfect_is_1():
    a = [1, 3, 5, 7, 9, 10, 2]
    assert cohens_kappa(a, a) == pytest.approx(1.0)
    assert cohens_kappa(a, a, weights="quadratic") == pytest.approx(1.0)


def test_kappa_chance_near_0():
    rng = np.random.default_rng(0)
    a, b = rng.integers(1, 11, 5000).tolist(), rng.integers(1, 11, 5000).tolist()
    assert abs(cohens_kappa(a, b)) < 0.05
    assert abs(cohens_kappa(a, b, weights="quadratic")) < 0.05


def test_kappa_known_value():
    # classic 2x2: observed agreement 0.7, expected 0.5 -> kappa 0.4
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_kappa_degenerate_returns_nan():
    assert math.isnan(cohens_kappa([5, 5, 5], [5, 5, 5]))
    with pytest.raises(ValueError):
        cohens_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_weighted_kappa_penalises_distance():
    a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3
    near = [min(10, x + 1) for x in a]
    far = [11 - x for x in a]
    assert cohens_kappa(a, near) == pytest.approx(cohens_kappa(a, far), abs=0.15)  # unweighted barely cares
    assert cohens_kappa(a, near, weights="quadratic") > 0.9
    assert cohens_kappa(a, far, weights="quadratic") < 0


def test_binarize():
    assert binarize([1, 6, 7, 10], 7) == [0, 0, 1, 1]


# --- threshold ---

def fit(labels, js, tmp_path, name="threshold.json", **kw):
    return fit_threshold(labels, js, path=tmp_path / name, mode="array", model="m", provider="anthropic", **kw)


def test_threshold_maximizes_agreement(tmp_path):
    human = [2, 3, 4, 5, 6, 7, 8, 9, 10, 8]
    js = [1, 2, 3, 4, 5, 6, 6, 8, 9, 7]  # judge runs one point low: best cut is 6
    t = fit(L(human), js, tmp_path)
    assert t == 6
    rec = json.loads((tmp_path / "threshold.json").read_text())
    assert rec["threshold"] == 6 and rec["balanced_accuracy"] == pytest.approx(1.0)
    assert rec["human_positive_min"] == 7 and rec["n_pairs"] == 10 and rec["n_positives"] == 5
    assert rec["prompt_version"] == judge.PROMPT_VERSION and len(rec["prompt_sha256"]) == 64
    assert rec["judge_mode"] == "array" and rec["judge_model"] == "m" and rec["judge_provider"] == "anthropic"
    assert rec["date"] == date.today().isoformat()


def test_threshold_tie_breaks_higher(tmp_path):
    human = [1, 2, 8, 9]
    js = [2, 3, 8, 9]  # any cut 4..8 separates perfectly
    assert fit(L(human), js, tmp_path) == 8


def test_threshold_needs_both_classes(tmp_path):
    with pytest.raises(ValueError):
        fit(L([8, 9]), [8, 9], tmp_path)
    with pytest.raises(ValueError):
        fit(L([8, 2]), [8], tmp_path)


def test_threshold_file_not_overwritten(tmp_path):
    p = tmp_path / "threshold.json"
    p.write_text('{"threshold": 3}')
    with pytest.raises(FileExistsError):
        fit(L([1, 9]), [1, 9], tmp_path)
    assert json.loads(p.read_text()) == {"threshold": 3}


def test_positive_count_reported():
    assert count_positives(L([1, 7, 6, 9, 10])) == 3
    assert count_positives(L([1, 7, 6, 9, 10]), human_positive_min=9) == 2
    assert count_positives([6.5, 7.0, 8.5]) == 2  # mean human scores work too


# --- array vs pair ---

def test_array_vs_pair_report_recommendation():
    human = L([1, 3, 5, 7, 9, 10])
    same = [1, 3, 5, 7, 9, 10]
    r = array_vs_pair_gap(human, same, same)
    assert r.mean_abs_diff == 0 and not r.recommend_pair_mode
    assert r.spearman_array_human == pytest.approx(1.0)
    r = array_vs_pair_gap(human, [3, 5, 7, 9, 10, 10], same)  # differ by about 1.7 on average
    assert r.mean_abs_diff > 1.0 and r.recommend_pair_mode
    r = array_vs_pair_gap(human, [3, 1, 2, 4, 9, 10], [1, 2, 3, 4, 9, 10])  # small diff, array ranks worse
    assert r.mean_abs_diff <= 1.0 and r.spearman_array_human < r.spearman_pair_human - 0.1
    assert r.recommend_pair_mode


# --- validate ---

def test_validate_judge_ok_to_freeze_rules():
    base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3  # 12 positives (7..10) of 30
    a, b = L(base, "a"), L(base, "b")
    js = {l.pair_id: l.score for l in a}
    r = validate_judge(a, b, js)
    assert r["ok_to_freeze"] and r["n_positives"] == 12 and r["n_pairs"] == 30
    assert r["human_human_kappa_quadratic"] == pytest.approx(1.0)
    assert r["judge_human_spearman"] == pytest.approx(1.0)
    assert r["judge_human_kappa_quadratic"] == pytest.approx(1.0)
    # humans disagree -> kappa below 0.6
    noisy = L([11 - x for x in base], "b")
    assert not validate_judge(a, noisy, js)["ok_to_freeze"]
    # judge unrelated to humans -> spearman below 0.5
    assert not validate_judge(a, b, {l.pair_id: 11 - l.score for l in a})["ok_to_freeze"]
    # too few positives
    low = [1, 2, 3, 4, 5, 6, 7] * 3  # 3 positives
    la, lb = L(low, "a"), L(low, "b")
    r = validate_judge(la, lb, {l.pair_id: l.score for l in la})
    assert r["n_positives"] == 3 and not r["ok_to_freeze"]
    # rules can be made stricter, never weaker
    assert not validate_judge(a, b, js, min_positives=13)["ok_to_freeze"]
    with pytest.raises(ValueError):
        validate_judge(la, lb, {l.pair_id: l.score for l in la}, min_positives=3)
    # pair id sets must match
    with pytest.raises(ValueError):
        validate_judge(a, b[:-1], js)


def test_validation_config_rejects_weaker_rules():
    from navigator.config.loader import JudgeValidationConfig
    for bad in ({"min_human_kappa": 0.59}, {"min_positives": 9}, {"min_judge_spearman": 0.49},
                {"human_positive_min": 6}):
        with pytest.raises(ValueError):
            JudgeValidationConfig(**bad)
    JudgeValidationConfig(min_human_kappa=0.7, min_positives=12, min_judge_spearman=0.6)  # stricter is fine


def test_validate_refuses_same_labeler_name_in_two_files():
    base = [1, 5, 9, 2]
    with pytest.raises(ValueError, match="labeler"):
        validate_judge(L(base, "a"), L([2, 5, 9, 1], "a"), {f"p{i}": 5 for i in range(4)})
    mixed = L(base, "a")[:2] + L(base, "c")[2:]
    with pytest.raises(ValueError, match="labeler"):
        validate_judge(mixed, L(base, "b"), {f"p{i}": 5 for i in range(4)})


def test_partial_pair_failure_lists_missing_ids():
    base = [1, 5, 9, 2]
    with pytest.raises(ValueError, match="p3"):
        validate_judge(L(base, "a"), L(base, "b"), {f"p{i}": 5 for i in range(3)})


# --- pairs ---

SYSTEMS = ("S", "A", "B")


def fixture_inputs(topics=("t1", "t2"), systems=SYSTEMS, n_gaps=4, n_papers=30):
    pools = {t: [Paper(id=f"{t}p{i}", title=f"{t} paper {i}", abstract=f"abstract {i}",
                       published=date(2025, 9, 1), source="x") for i in range(n_papers)] for t in topics}
    outputs, scores = {}, {}
    for s in systems:
        outputs[s], scores[s] = {}, {}
        for t in topics:
            gaps = [Gap(text=f"{s} {t} gap {g}", rank=g + 1) for g in range(n_gaps)]
            outputs[s][t] = gaps
            # every pool paper scored, deterministic spread over 1..10
            scores[s][t] = [{p.id: (i + g + len(s)) % 10 + 1 for i, p in enumerate(pools[t])} for g in range(n_gaps)]
    return outputs, pools, scores


def mk(outputs, pools, scores, **kw):
    kw.setdefault("dev_topics", sorted(pools))
    kw.setdefault("split_path", "/nonexistent/split.json")
    kw.setdefault("salt", "testsalt")
    return make_pairs(outputs, pools, scores, embedder=HashEmb(), **kw)


def _bin(score):
    return next(i for i, (lo, hi) in enumerate(BINS) if lo <= score <= hi)


def test_pairs_stratified_across_systems_and_bins():
    pairs = mk(*fixture_inputs(), n=48)
    assert len(pairs) == 48 and len({p.pair_id for p in pairs}) == 48
    cells = Counter((p.system, _bin(p.judge_score)) for p in pairs)
    assert set(cells) == {(s, b) for s in SYSTEMS for b in range(4)}
    assert set(cells.values()) == {4}  # 48 / 12 strata, all available


def test_pairs_shortfall_redistributed():
    outputs, pools, scores = fixture_inputs()
    for s in SYSTEMS:  # almost nothing scores 9-10: one such pair in total
        for t in pools:
            for d in scores[s][t]:
                for k in d:
                    d[k] = min(d[k], 8)
    top = matcher.top_k_similar(outputs["S"]["t1"][0], pools["t1"], 20, embedder=HashEmb())[0]
    scores["S"]["t1"][0][top.id] = 10
    pairs = mk(outputs, pools, scores, n=40)
    assert len(pairs) == 40
    assert sum(_bin(p.judge_score) == 3 for p in pairs) == 1


def test_pairs_refuse_system_C():
    outputs, pools, scores = fixture_inputs(systems=("S", "C"))
    with pytest.raises(ValueError, match="C"):
        mk(outputs, pools, scores, n=10)


def test_pairs_refuse_test_topics(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"dev": ["t1"], "test": ["t2"], "dry": []}))
    with pytest.raises(ValueError, match="t2"):
        mk(*fixture_inputs(), n=10, split_path=split, dev_topics=None)
    with pytest.raises(ValueError, match="t2"):
        mk(*fixture_inputs(), n=10, split_path=split, dev_topics=["t1", "t2"])
    assert mk(*fixture_inputs(topics=("t1",)), n=10, split_path=split, dev_topics=None)
    # without a split file the dev topics must be given explicitly, and only those may appear
    with pytest.raises(ValueError):
        mk(*fixture_inputs(), n=10, dev_topics=None)
    with pytest.raises(ValueError, match="t2"):
        mk(*fixture_inputs(), n=10, dev_topics=["t1"])


def test_pairs_are_from_matcher_top20():
    outputs, pools, scores = fixture_inputs(n_papers=40)
    pairs = mk(outputs, pools, scores, n=60)
    by_text = {g.text: g for s in outputs for t in outputs[s] for g in outputs[s][t]}
    for p in pairs:
        short = matcher.top_k_similar(by_text[p.gap_text], pools[p.topic], 20, embedder=HashEmb())
        assert p.paper_id in {q.id for q in short}


def test_pairs_deterministic_for_seed():
    a = mk(*fixture_inputs(), n=30, seed=1)
    b = mk(*fixture_inputs(), n=30, seed=1)
    c = mk(*fixture_inputs(), n=30, seed=2)
    assert a == b and a != c
    d = mk(*fixture_inputs(), n=30, seed=1, salt="other")
    assert [p.paper_id for p in d] == [p.paper_id for p in a] and {p.pair_id for p in d}.isdisjoint(p.pair_id for p in a)


def test_pairs_capped_per_gap_per_bin():
    outputs, pools, scores = fixture_inputs(n_gaps=1)
    pairs = mk(outputs, pools, scores, n=1000)
    cells = Counter((p.system, p.topic, p.gap_text, _bin(p.judge_score)) for p in pairs)
    assert max(cells.values()) == 2


def test_make_pairs_writes_blind_and_key_files(tmp_path):
    pairs = mk(*fixture_inputs(), n=24)
    blind, key = write_pair_files(pairs, "testsalt", tmp_path)
    assert blind == tmp_path / "pairs_blind.json" and key == tmp_path / "pairs_key.json"
    b, k = json.loads(blind.read_text()), json.loads(key.read_text())
    assert [r["pair_id"] for r in b] == [p.pair_id for p in pairs]
    assert k["salt"] == "testsalt"
    for p in pairs:
        assert k["pairs"][p.pair_id] == {"system": p.system, "topic": p.topic, "paper_id": p.paper_id,
                                         "judge_score": p.judge_score}
    with pytest.raises(FileExistsError):  # never overwrite pairs that may already be labeled
        write_pair_files(pairs, "testsalt", tmp_path)


def test_blind_file_has_no_system_topic_score_or_encoding_pair_ids(tmp_path):
    pairs = mk(*fixture_inputs(), n=24)
    blind, _ = write_pair_files(pairs, "testsalt", tmp_path)
    text = blind.read_text()
    rows = json.loads(text)
    assert all(set(r) == {"pair_id", "gap_text", "paper_title", "paper_abstract"} for r in rows)
    for word in ("system", "topic", "judge", "score", "paper_id"):
        assert word not in text
    import hashlib
    for i, (r, p) in enumerate(zip(rows, pairs)):
        assert r["pair_id"] == hashlib.sha256(f"testsalt\0{i}".encode()).hexdigest()[:12]
        assert p.paper_id not in r["pair_id"] and p.topic not in r["pair_id"]


# --- freeze ---

def prompt_copy(tmp_path):
    prompt = tmp_path / "judge_prompt.txt"
    prompt.write_text("# judge_prompt v9\nrate things\n")
    jpy = tmp_path / "judge.py"
    jpy.write_bytes(pathlib.Path(judge.__file__).read_bytes())
    return prompt, jpy


def freeze_kw(prompt, jpy, **kw):
    return dict(dict(prompt_path=prompt, judge_py_path=jpy, mode="array", threshold=7, model="m",
                     provider="anthropic"), **kw)


def test_freeze_writes_once_and_records_prompt_hash(tmp_path):
    import hashlib
    prompt, jpy = prompt_copy(tmp_path)
    out = tmp_path / "frozen.json"
    rec = freeze_judge(**freeze_kw(prompt, jpy, mode="pair"), path=out)
    got = json.loads(out.read_text())
    assert got == rec and got["prompt_sha256"] == hashlib.sha256(prompt.read_bytes()).hexdigest()
    assert got["judge_py_sha256"] == hashlib.sha256(jpy.read_bytes()).hexdigest()
    assert got["prompt_version"] == "v9" and got["mode"] == "pair" and got["threshold"] == 7 and got["model"] == "m"
    with pytest.raises(FileExistsError):
        freeze_judge(**freeze_kw(prompt, jpy, threshold=5), path=out)
    assert json.loads(out.read_text()) == got
    assert list(tmp_path.glob("*.tmp")) == []


def check(prompt, jpy, out, **kw):
    kw = dict(dict(threshold=7, model="m", provider="anthropic"), **kw)
    mode = kw.pop("mode", "array")
    return assert_frozen_matches(prompt, mode, judge_py_path=jpy, path=out, **kw)


def test_assert_frozen_matches_detects_prompt_change(tmp_path):
    prompt, jpy = prompt_copy(tmp_path)
    out = tmp_path / "frozen.json"
    with pytest.raises(JudgeNotFrozen):
        check(prompt, jpy, out)
    freeze_judge(**freeze_kw(prompt, jpy), path=out)
    check(prompt, jpy, out)
    for bad in ({"mode": "pair"}, {"threshold": 6}):
        with pytest.raises(FrozenMismatch):
            check(prompt, jpy, out, **bad)
    prompt.write_text("# judge_prompt v9\nrate things kindly\n")
    with pytest.raises(FrozenMismatch):
        check(prompt, jpy, out)


def test_changing_judge_py_constant_trips_frozen_check(tmp_path):
    prompt, jpy = prompt_copy(tmp_path)
    out = tmp_path / "frozen.json"
    freeze_judge(**freeze_kw(prompt, jpy), path=out)
    jpy.write_text(jpy.read_text().replace("ABSTRACT_CHARS = 1200", "ABSTRACT_CHARS = 1300"))
    with pytest.raises(FrozenMismatch, match="judge.py"):
        check(prompt, jpy, out)


def test_configured_judge_model_must_match_frozen(tmp_path):
    prompt, jpy = prompt_copy(tmp_path)
    out = tmp_path / "frozen.json"
    freeze_judge(**freeze_kw(prompt, jpy), path=out)
    for bad in ({"model": "other"}, {"provider": "groq"}, {"model": None}):
        with pytest.raises(FrozenMismatch):
            check(prompt, jpy, out, **bad)


def test_freeze_failure_leaves_nothing_frozen(tmp_path, monkeypatch):
    from navigator.scoring import freeze
    real, calls = os.replace, []

    def flaky(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("disk full")
        real(src, dst)
    monkeypatch.setattr(freeze.os, "replace", flaky)
    a, b = tmp_path / "threshold.json", tmp_path / "frozen.json"
    with pytest.raises(OSError):
        freeze.write_records({a: {"x": 1}, b: {"y": 2}})
    assert not a.exists() and not b.exists() and list(tmp_path.iterdir()) == []


# --- CLI ---

def blind_file(tmp_path, n=3, **over):
    pairs = [Pair(pair_id="", topic="TOPICMARK", system="SYSMARK", gap_text=over.get("gap", f"gap text {i}"),
                  paper_id=f"PAPERMARK{i}", paper_title=f"title {i}",
                  paper_abstract=over.get("abstract", f"abstract {i}"), judge_score=9) for i in range(n)]
    from navigator.labeling.make_pairs import assign_ids
    pairs = assign_ids(pairs, "salt")
    blind, key = write_pair_files(pairs, "salt", tmp_path)
    return blind, key, pairs


def feeder(answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_cli_label_blind_resume_and_separate_files(tmp_path):
    path, _, _ = blind_file(tmp_path)
    other = tmp_path / "labels_bob.jsonl"
    other.write_text('{"pair_id": "id0", "labeler": "bob", "score": 2}\n')
    key = tmp_path / "pairs_key.json"
    os.chmod(other, 0)  # any attempt to open the other labeler's file (or the key) fails the test
    os.chmod(key, 0)
    shown = []
    try:
        # bad inputs are re-asked; q stops after two labels
        n = cli.label_session(path, "alice", input_fn=feeder(["11", "x", "4", "8", "q"]), print_fn=shown.append)
        assert n == 2
        own = tmp_path / "labels_alice.jsonl"
        rows = [json.loads(line) for line in own.read_text().splitlines()]
        assert [r["score"] for r in rows] == [4, 8] and all(r["labeler"] == "alice" for r in rows)
        text = "\n".join(map(str, shown))
        assert "gap text" in text and "title" in text and "abstract" in text
        assert all(line in text for line in judge.RUBRIC)
        # resume: only the third pair is asked
        shown.clear()
        assert cli.label_session(path, "alice", input_fn=feeder(["5"]), print_fn=shown.append) == 1
        rows = [json.loads(line) for line in own.read_text().splitlines()]
        assert len(rows) == 3 and len({r["pair_id"] for r in rows}) == 3
        assert cli.label_session(path, "alice", input_fn=feeder([]), print_fn=shown.append) == 0
    finally:
        os.chmod(other, 0o600)
        os.chmod(key, 0o600)
    assert other.read_text() == '{"pair_id": "id0", "labeler": "bob", "score": 2}\n'
    with pytest.raises(ValueError):
        cli.label_session(path, "../evil", input_fn=feeder([]), print_fn=shown.append)


def test_cli_display_hides_pair_id_topic_and_system(tmp_path):
    path, _, pairs = blind_file(tmp_path)
    shown = []
    cli.label_session(path, "alice", input_fn=feeder(["5"] * 3), print_fn=shown.append)
    text = "\n".join(shown)
    for secret in ("SYSMARK", "TOPICMARK", "PAPERMARK", "9", "judge", "score", *(p.pair_id for p in pairs)):
        assert secret.lower() not in text.lower().replace("score 1-10", "")


def test_cli_refuses_file_with_judge_score_or_system_keys(tmp_path):
    for leak in ("system", "topic", "judge_score"):
        p = tmp_path / f"{leak}.json"
        p.write_text(json.dumps([{"pair_id": "a", "gap_text": "g", "paper_title": "t", "paper_abstract": "x",
                                  leak: "S"}]))
        with pytest.raises(ValueError, match=leak):
            cli.label_session(p, "alice", input_fn=feeder([]), print_fn=lambda *_: None)
        assert not (tmp_path / "labels_alice.jsonl").exists()


def test_labeling_display_uses_judge_clipping(tmp_path):
    long_gap, long_abs = "G" * 700 + "<b>", "A" * 1300
    path, _, _ = blind_file(tmp_path, n=1, gap=long_gap, abstract=long_abs)
    shown = []
    cli.label_session(path, "alice", input_fn=feeder(["5"]), print_fn=shown.append)
    text = "\n".join(shown)
    assert "G" * 600 in text and "G" * 601 not in text
    assert "A" * 1200 in text and "A" * 1201 not in text
    g, t, a = judge.judge_view(long_gap, "title 0", long_abs)
    assert g in text and a in text


def test_cli_label_order_differs_per_labeler(tmp_path):
    path, _, _ = blind_file(tmp_path, n=8)
    order = {}
    for who in ("alice", "bob"):
        cli.label_session(path, who, input_fn=feeder(["5"] * 8), print_fn=lambda *_: None)
        order[who] = [json.loads(line)["pair_id"] for line in (tmp_path / f"labels_{who}.jsonl").read_text().splitlines()]
    assert sorted(order["alice"]) == sorted(order["bob"]) and order["alice"] != order["bob"]


def test_rubric_text_shared_with_judge_prompt():
    assert judge.RUBRIC and all(line in judge.SYSTEM for line in judge.RUBRIC)
    assert [line.split(" = ")[0] for line in judge.RUBRIC] == ["1", "4", "7", "10"]
    assert cli.RUBRIC is judge.RUBRIC


# --- validate / freeze end to end ---

BASE = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3
PROMPT_SHA = __import__("hashlib").sha256(judge.PROMPT_PATH.read_bytes()).hexdigest()


def _contract():  # the current judge contract, as the dev baseline and pair-scores record it (final review I1)
    from navigator.config.loader import load_config
    from navigator.scoring import freeze
    cfg = load_config(pathlib.Path(cli.ROOT) / "navigator/config/base.yaml")
    return freeze.judge_contract(cfg.judge.provider, cfg.judge.model)


@pytest.fixture
def labeled(tmp_path, monkeypatch):
    from navigator.labeling import agreement
    from navigator.scoring import freeze
    monkeypatch.setattr(freeze, "FROZEN_PATH", tmp_path / "frozen.json")
    monkeypatch.setattr(agreement, "THRESHOLD_PATH", tmp_path / "threshold.json")
    from navigator.labeling.make_pairs import assign_ids
    pairs = assign_ids([Pair(pair_id="", topic="t", system="S", gap_text=f"g{i}", paper_id=f"x{i}", paper_title="t",
                             paper_abstract="a", judge_score=s) for i, s in enumerate(BASE)], "salt")
    blind, key = write_pair_files(pairs, "salt", tmp_path, prompt_sha256=PROMPT_SHA,
                                  contract=_contract())  # made by make-pairs --inputs

    def labels(who, scores):
        f = tmp_path / f"labels_{who}.jsonl"
        f.write_text("".join(json.dumps({"pair_id": p.pair_id, "labeler": who, "score": s}) + "\n"
                             for p, s in zip(pairs, scores)))
        return f

    def pair_scores(scores, name="pair_scores.json", sha=PROMPT_SHA):
        f = tmp_path / name
        f.write_text(json.dumps({"prompt_sha256": sha, **_contract(),
                                 "scores": {p.pair_id: s for p, s in zip(pairs, scores)}}))
        return f

    def args(a="a", b="b", ps=True):
        out = ["--blind", str(blind), "--key", str(key), "--labels-a", str(tmp_path / f"labels_{a}.jsonl"),
               "--labels-b", str(tmp_path / f"labels_{b}.jsonl")]
        return out + (["--pair-scores", str(pair_scores(BASE))] if ps else [])
    labels("a", BASE)
    labels("b", BASE)
    return dict(tmp=tmp_path, pairs=pairs, blind=blind, key=key, labels=labels, pair_scores=pair_scores, args=args)


def test_cli_validate_and_freeze_end_to_end(labeled):
    t = labeled["tmp"]
    assert cli.main(["validate", *labeled["args"]()]) == 0 and not (t / "frozen.json").exists()
    assert cli.main(["freeze", *labeled["args"](), "--mode", "array"]) == 0
    rec = json.loads((t / "frozen.json").read_text())
    assert rec["mode"] == "array" and rec["threshold"] == 7
    assert json.loads((t / "threshold.json").read_text())["threshold"] == 7
    with pytest.raises(FileExistsError):
        cli.main(["freeze", *labeled["args"](), "--mode", "array"])


def test_validate_refuses_same_file_twice(labeled):
    with pytest.raises(ValueError, match="same"):
        cli.main(["validate", *labeled["args"]("a", "a")])
    t = labeled["tmp"]
    link = t / "labels_a2.jsonl"
    os.symlink(t / "labels_a.jsonl", link)
    with pytest.raises(ValueError, match="same"):
        cli.main(["validate", *labeled["args"]("a", "a2")])


def test_validate_refuses_identical_label_content(labeled):
    t = labeled["tmp"]
    (t / "labels_c.jsonl").write_bytes((t / "labels_a.jsonl").read_bytes())
    with pytest.raises(ValueError, match="identical"):
        cli.main(["validate", *labeled["args"]("a", "c")])


def test_freeze_requires_pair_scores(labeled):
    with pytest.raises(SystemExit):
        cli.main(["freeze", *labeled["args"](ps=False), "--mode", "array"])
    assert not (labeled["tmp"] / "frozen.json").exists()


def test_freeze_refuses_array_when_pair_recommended(labeled, capsys):
    a = labeled["args"](ps=False)
    off = [min(10, s + 2) for s in BASE]  # pair mode differs by about 2 points
    a += ["--pair-scores", str(labeled["pair_scores"](off, "off.json"))]
    assert cli.main(["freeze", *a, "--mode", "array"]) == 2
    assert "pair" in capsys.readouterr().err
    assert not (labeled["tmp"] / "frozen.json").exists() and not (labeled["tmp"] / "threshold.json").exists()


def test_frozen_json_records_report_rules_and_hashes(labeled):
    import hashlib
    t = labeled["tmp"]
    assert cli.main(["freeze", *labeled["args"](), "--mode", "array"]) == 0
    rec = json.loads((t / "frozen.json").read_text())
    assert rec["validation"]["array"]["ok_to_freeze"] and "array_vs_pair" in rec["validation"]
    assert rec["rules"] == {"human_positive_min": 7, "min_human_kappa": 0.6, "min_positives": 10,
                            "min_judge_spearman": 0.5}
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    assert rec["files"]["pairs_blind"] == sha(labeled["blind"]) and rec["files"]["pairs_key"] == sha(labeled["key"])
    assert rec["files"]["labels_a"] == sha(t / "labels_a.jsonl") and rec["files"]["labels_b"] == sha(t / "labels_b.jsonl")
    assert rec["files"]["pair_scores"] == sha(t / "pair_scores.json")
    assert len(rec["judge_py_sha256"]) == 64


def test_pair_mode_scores_from_blind_and_key(labeled):
    from tests.test_judge import FakeJudge
    fake = FakeJudge(lambda user: '{"c1": 6}')
    fake.spec = None
    got = cli.pair_mode_scores(labeled["blind"], labeled["key"], fake)
    assert got == {p.pair_id: 6 for p in labeled["pairs"]}


# --- freeze refuses scores made under another judge prompt (Task 19 review I-1) ---

def _set_key_sha(labeled, sha):
    k = json.loads(labeled["key"].read_text())
    labeled["key"].write_text(json.dumps({**k, "prompt_sha256": sha}))


def _freeze_args(labeled, ps_sha=PROMPT_SHA):
    a = labeled["args"](ps=False)
    return ["freeze", *a, "--pair-scores", str(labeled["pair_scores"](BASE, "ps.json", sha=ps_sha)), "--mode", "array"]


def test_freeze_refuses_when_pairs_key_prompt_differs(labeled, capsys):
    from navigator.labeling.make_pairs import PromptMismatch, assert_freeze_prompt
    _set_key_sha(labeled, "0" * 64)
    with pytest.raises(PromptMismatch, match="pairs_key"):
        assert_freeze_prompt(labeled["key"], labeled["pair_scores"](BASE), judge.PROMPT_PATH)
    assert cli.main(_freeze_args(labeled)) == 2
    assert "prompt" in capsys.readouterr().err
    assert not (labeled["tmp"] / "frozen.json").exists() and not (labeled["tmp"] / "threshold.json").exists()


def test_freeze_refuses_when_pair_scores_prompt_differs(labeled, capsys):
    assert cli.main(_freeze_args(labeled, ps_sha="1" * 64)) == 2
    assert "pair" in capsys.readouterr().err and not (labeled["tmp"] / "frozen.json").exists()
    flat = labeled["tmp"] / "flat.json"  # the old format carries no prompt sha256 at all
    flat.write_text(json.dumps({p.pair_id: s for p, s in zip(labeled["pairs"], BASE)}))
    a = ["freeze", *labeled["args"](ps=False), "--pair-scores", str(flat), "--mode", "array"]
    assert cli.main(a) == 2 and not (labeled["tmp"] / "frozen.json").exists()


def test_freeze_refuses_null_prompt_sha(labeled, capsys):
    _set_key_sha(labeled, None)
    assert cli.main(_freeze_args(labeled)) == 2
    assert "make-pairs --inputs" in capsys.readouterr().err and not (labeled["tmp"] / "frozen.json").exists()
    _set_key_sha(labeled, PROMPT_SHA)
    assert cli.main(_freeze_args(labeled, ps_sha=None)) == 2


def test_freeze_passes_when_both_match(labeled):
    assert cli.main(_freeze_args(labeled)) == 0
    assert json.loads((labeled["tmp"] / "frozen.json").read_text())["mode"] == "array"


def test_pair_scores_records_prompt_sha(labeled, monkeypatch):
    monkeypatch.setattr(cli, "pair_mode_scores", lambda b, k, llm: {p.pair_id: 6 for p in labeled["pairs"]})
    out = labeled["tmp"] / "new_ps.json"
    assert cli.main(["pair-scores", "--blind", str(labeled["blind"]), "--key", str(labeled["key"]), "--out", str(out),
                     "--cap", "1"]) == 0
    rec = json.loads(out.read_text())
    assert rec["prompt_sha256"] == judge.PROMPT_SHA256 == PROMPT_SHA and len(rec["scores"]) == len(labeled["pairs"])


def _inputs(tmp_path, sha=PROMPT_SHA):
    pool = [Paper(id=f"f{i}", title=f"future {i}", abstract="abs", published=date(2025, 9, 1), source="x")
            for i in range(25)]
    t = json.loads((pathlib.Path(cli.ROOT) / "navigator/topics/split.json").read_text())["dev"][0]
    d = {"outputs": {"S": {t: [{"text": "a gap", "rank": 1}]}}, "pools": {t: [p.model_dump(mode="json") for p in pool]},
         "judge_scores": {"S": {t: [{p.id: i % 10 + 1 for i, p in enumerate(pool)}]}}, "prompt_sha256": sha,
         **_contract()}
    f = tmp_path / "inputs.json"
    f.write_text(json.dumps(d))
    for k in ("outputs", "pools", "judge_scores"):
        (tmp_path / f"{k}.json").write_text(json.dumps(d[k]))
    return f


def test_pairs_key_records_prompt_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "SpecterEmbedder", HashEmb)
    f = _inputs(tmp_path)
    (tmp_path / "a").mkdir()
    assert cli.main(["make-pairs", "--inputs", str(f), "--out-dir", str(tmp_path / "a"), "--n", "5"]) == 0
    assert json.loads((tmp_path / "a" / "pairs_key.json").read_text())["prompt_sha256"] == PROMPT_SHA
    (tmp_path / "b").mkdir()
    assert cli.main(["make-pairs", *[x for k in ("outputs", "pools", "judge_scores")
                                     for x in (f"--{k.replace('_', '-')}", str(tmp_path / f"{k}.json"))],
                     "--out-dir", str(tmp_path / "b"), "--n", "5"]) == 0
    assert json.loads((tmp_path / "b" / "pairs_key.json").read_text())["prompt_sha256"] is None


# ---------------- Task 21 Group C ----------------

@pytest.mark.parametrize("rec", [
    {"pair_id": "x", "gap_text": {"system": "A"}, "paper_title": "t", "paper_abstract": "a"},
    {"pair_id": "x", "gap_text": "g", "paper_title": "t", "paper_abstract": [{"meta": {"topic": "ML01"}}]},
    {"pair_id": "x", "gap_text": "g", "paper_title": {"judge_score": 9}, "paper_abstract": "a"},
])
def test_C2_blind_file_refuses_forbidden_keys_at_any_level(rec, tmp_path):
    from navigator.labeling.make_pairs import read_blind
    p = tmp_path / "pairs_blind.json"
    p.write_text(json.dumps([rec]))
    with pytest.raises(ValueError, match="forbidden keys"):
        read_blind(p)
    with pytest.raises(ValueError, match="forbidden keys"):  # the CLI path: a clear error, never AttributeError
        cli.label_session(p, "alice", input_fn=lambda _: "q", print_fn=lambda *_: None)
    p.write_text(json.dumps(["not a record"]))
    with pytest.raises(ValueError, match="not an object"):
        read_blind(p)


def test_C2_labeler_names_casefolded_and_stripped():
    base = [1, 5, 9, 2]
    with pytest.raises(ValueError, match="labeler"):
        validate_judge(L(base, "Shaurya"), L([2, 5, 9, 1], " shaurya "), {f"p{i}": 5 for i in range(4)})


@pytest.mark.parametrize("cap", ["inf", "nan", "0", "-1"])
def test_C2_pair_scores_refuses_non_finite_cap(cap, tmp_path, capsys):
    rc = cli.main(["pair-scores", "--blind", "b", "--key", "k", "--out", str(tmp_path / "o.json"), "--cap", cap])
    assert rc == 2 and "finite positive" in capsys.readouterr().err


def test_C2_config_loaded_only_when_needed(tmp_path, monkeypatch):
    import navigator.config.loader as loader
    monkeypatch.setattr(loader, "load_config", lambda *a, **k: pytest.fail("config loaded for label"))
    path, _, _ = blind_file(tmp_path)
    seen = []
    monkeypatch.setattr(cli, "label_session", lambda pairs, who: seen.append(who) or 0)
    assert cli.main(["label", "--labeler", "alice", "--pairs", str(path)]) == 0 and seen == ["alice"]


# ---------------- final review I1: freeze checks the whole judge contract ----------------

def _set_key(labeled, **kv):
    k = json.loads(labeled["key"].read_text())
    labeled["key"].write_text(json.dumps({**k, **kv}))


@pytest.mark.parametrize("field,value,msg", [("judge_py_sha256", "0" * 64, "judge_py_sha256"),
                                             ("judge_model", "other-model", "judge_model"),
                                             ("judge_provider", None, "records no")])
def test_I1_freeze_refuses_stale_judge_contract_in_pairs_key(field, value, msg, labeled, capsys):
    _set_key(labeled, **{field: value})
    assert cli.main(_freeze_args(labeled)) == 2
    assert msg in capsys.readouterr().err and not (labeled["tmp"] / "frozen.json").exists()


def test_I1_freeze_refuses_pair_scores_without_or_with_other_contract(labeled, capsys):
    ps = labeled["pair_scores"](BASE, "ps_old.json")
    rec = json.loads(ps.read_text())
    ps.write_text(json.dumps({"prompt_sha256": rec["prompt_sha256"], "scores": rec["scores"]}))  # legacy file
    a = ["freeze", *labeled["args"](ps=False), "--pair-scores", str(ps), "--mode", "array"]
    assert cli.main(a) == 2 and "pair_scores records no" in capsys.readouterr().err
    ps.write_text(json.dumps({**rec, "judge_model": "x"}))
    assert cli.main(a) == 2 and not (labeled["tmp"] / "frozen.json").exists()


def test_I1_freeze_refuses_when_judge_py_changed_after_scoring(labeled, monkeypatch, tmp_path, capsys):
    from navigator.labeling import make_pairs as mpairs
    stale = tmp_path / "judge_edited.py"
    stale.write_text("# judge.py edited after the baseline\n")
    real = mpairs.assert_freeze_contract
    monkeypatch.setattr(cli, "assert_freeze_contract",
                        lambda k, p, pr, prov, mod: real(k, p, pr, prov, mod, judge_py_path=stale))
    assert cli.main(_freeze_args(labeled)) == 2 and "judge_py_sha256" in capsys.readouterr().err


def test_I1_pair_scores_records_judge_contract(labeled, monkeypatch):
    monkeypatch.setattr(cli, "pair_mode_scores", lambda b, k, llm: {p.pair_id: 6 for p in labeled["pairs"]})
    out = labeled["tmp"] / "ps_new.json"
    assert cli.main(["pair-scores", "--blind", str(labeled["blind"]), "--key", str(labeled["key"]), "--out",
                     str(out), "--cap", "1"]) == 0
    rec = json.loads(out.read_text())
    assert {k: rec[k] for k in ("judge_py_sha256", "judge_provider", "judge_model")} == _contract()


def test_I1_frozen_json_records_matcher_sha(labeled):
    import hashlib
    from navigator.scoring import freeze
    assert cli.main(_freeze_args(labeled)) == 0
    rec = json.loads((labeled["tmp"] / "frozen.json").read_text())
    assert rec["matcher_py_sha256"] == hashlib.sha256(freeze.MATCHER_PY.read_bytes()).hexdigest()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_I1_nan_or_inf_never_written_to_frozen_records(bad, tmp_path):
    from navigator.scoring import freeze
    a, b = tmp_path / "frozen.json", tmp_path / "threshold.json"
    with pytest.raises(ValueError, match="NaN or infinite"):
        freeze.write_records({a: {"threshold": 7}, b: {"balanced_accuracy": bad}})
    assert not a.exists() and not b.exists()


def test_M9_pair_scores_budget_stop_exits_3_writes_nothing(labeled, monkeypatch, capsys):
    from navigator.llm import BudgetExceeded

    def stop(*a):
        raise BudgetExceeded("total cap hit")
    monkeypatch.setattr(cli, "pair_mode_scores", stop)
    out = labeled["tmp"] / "ps_cap.json"
    rc = cli.main(["pair-scores", "--blind", str(labeled["blind"]), "--key", str(labeled["key"]), "--out", str(out),
                   "--cap", "1"])
    assert rc == 3 and not out.exists() and "Nothing was written" in capsys.readouterr().err
