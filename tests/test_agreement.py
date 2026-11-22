import json
import math
import os
from collections import Counter
from datetime import date

import numpy as np
import pytest

from navigator.labeling import cli
from navigator.labeling.agreement import (Label, array_vs_pair_gap, binarize, cohens_kappa, count_positives,
                                          fit_threshold, validate_judge)
from navigator.labeling.make_pairs import BINS, Pair, make_pairs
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
    # thresholds are configurable
    r = validate_judge(la, lb, {l.pair_id: l.score for l in la}, min_positives=3)
    assert r["ok_to_freeze"]
    # pair id sets must match
    with pytest.raises(ValueError):
        validate_judge(a, b[:-1], js)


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


# --- freeze ---

def test_freeze_writes_once_and_records_prompt_hash(tmp_path):
    prompt = tmp_path / "judge_prompt.txt"
    prompt.write_text("# judge_prompt v9\nrate things\n")
    out = tmp_path / "frozen.json"
    rec = freeze_judge(prompt_path=prompt, mode="pair", threshold=7, model="m", provider="anthropic", path=out)
    got = json.loads(out.read_text())
    import hashlib
    assert got == rec and got["prompt_sha256"] == hashlib.sha256(prompt.read_bytes()).hexdigest()
    assert got["prompt_version"] == "v9" and got["mode"] == "pair" and got["threshold"] == 7 and got["model"] == "m"
    with pytest.raises(FileExistsError):
        freeze_judge(prompt_path=prompt, mode="array", threshold=5, model="m", provider="anthropic", path=out)
    assert json.loads(out.read_text()) == got


def test_assert_frozen_matches_detects_prompt_change(tmp_path):
    prompt = tmp_path / "judge_prompt.txt"
    prompt.write_text("# judge_prompt v9\nrate things\n")
    out = tmp_path / "frozen.json"
    with pytest.raises(JudgeNotFrozen):
        assert_frozen_matches(prompt, "array", path=out)
    freeze_judge(prompt_path=prompt, mode="array", threshold=7, model="m", provider="anthropic", path=out)
    assert_frozen_matches(prompt, "array", path=out)
    assert_frozen_matches(prompt, "array", threshold=7, path=out)
    with pytest.raises(FrozenMismatch):
        assert_frozen_matches(prompt, "pair", path=out)
    with pytest.raises(FrozenMismatch):
        assert_frozen_matches(prompt, "array", threshold=6, path=out)
    prompt.write_text("# judge_prompt v9\nrate things kindly\n")
    with pytest.raises(FrozenMismatch):
        assert_frozen_matches(prompt, "array", path=out)


# --- CLI ---

def pairs_file(tmp_path, n=3):
    pairs = [Pair(pair_id=f"id{i}", topic="t1", system="SYSMARK", gap_text=f"gap text {i}", paper_id=f"x{i}",
                  paper_title=f"title {i}", paper_abstract=f"abstract {i}", judge_score=9) for i in range(n)]
    path = tmp_path / "pairs.json"
    cli.write_pairs(pairs, path)
    return path


def feeder(answers):
    it = iter(answers)
    return lambda prompt="": next(it)


def test_cli_label_blind_resume_and_separate_files(tmp_path):
    path = pairs_file(tmp_path)
    other = tmp_path / "labels_bob.jsonl"
    other.write_text('{"pair_id": "id0", "labeler": "bob", "score": 2}\n')
    os.chmod(other, 0)  # any attempt to open the other labeler's file fails the test
    shown = []
    try:
        # bad inputs are re-asked; q stops after two labels
        n = cli.label_session(path, "alice", input_fn=feeder(["11", "x", "4", "8", "q"]), print_fn=shown.append)
        assert n == 2
        own = tmp_path / "labels_alice.jsonl"
        rows = [json.loads(line) for line in own.read_text().splitlines()]
        assert [r["score"] for r in rows] == [4, 8] and all(r["labeler"] == "alice" for r in rows)
        text = "\n".join(map(str, shown))
        assert "SYSMARK" not in text and "9" not in text and "judge" not in text.lower()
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
    assert other.read_text() == '{"pair_id": "id0", "labeler": "bob", "score": 2}\n'
    with pytest.raises(ValueError):
        cli.label_session(path, "../evil", input_fn=feeder([]), print_fn=shown.append)


def test_cli_label_order_differs_per_labeler(tmp_path):
    path = pairs_file(tmp_path, n=8)
    order = {}
    for who in ("alice", "bob"):
        shown = []
        cli.label_session(path, who, input_fn=feeder(["5"] * 8), print_fn=shown.append)
        order[who] = [json.loads(line)["pair_id"] for line in (tmp_path / f"labels_{who}.jsonl").read_text().splitlines()]
    assert sorted(order["alice"]) == sorted(order["bob"]) and order["alice"] != order["bob"]


def test_rubric_text_shared_with_judge_prompt():
    assert judge.RUBRIC and all(line in judge.SYSTEM for line in judge.RUBRIC)
    assert [line.split(" = ")[0] for line in judge.RUBRIC] == ["1", "4", "7", "10"]
    assert cli.RUBRIC is judge.RUBRIC


def test_cli_validate_and_freeze_end_to_end(tmp_path, monkeypatch, capsys):
    from navigator.labeling import agreement
    from navigator.scoring import freeze
    monkeypatch.setattr(freeze, "FROZEN_PATH", tmp_path / "frozen.json")
    monkeypatch.setattr(agreement, "THRESHOLD_PATH", tmp_path / "threshold.json")
    base = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] * 3
    pairs = [Pair(pair_id=f"p{i}", topic="t", system="S", gap_text="g", paper_id=f"x{i}", paper_title="t",
                  paper_abstract="a", judge_score=s) for i, s in enumerate(base)]
    path = tmp_path / "pairs.json"
    cli.write_pairs(pairs, path)
    for who in ("a", "b"):
        (tmp_path / f"labels_{who}.jsonl").write_text(
            "".join(json.dumps({"pair_id": f"p{i}", "labeler": who, "score": s}) + "\n" for i, s in enumerate(base)))
    args = ["--pairs", str(path), "--labels-a", str(tmp_path / "labels_a.jsonl"),
            "--labels-b", str(tmp_path / "labels_b.jsonl")]
    assert cli.main(["validate", *args]) == 0 and not (tmp_path / "frozen.json").exists()
    assert cli.main(["freeze", *args, "--mode", "pair"]) == 2  # pair mode needs pair scores
    assert cli.main(["freeze", *args, "--mode", "array"]) == 0
    rec = json.loads((tmp_path / "frozen.json").read_text())
    assert rec["mode"] == "array" and rec["threshold"] == 7
    assert json.loads((tmp_path / "threshold.json").read_text())["threshold"] == 7
    assert_frozen_matches(judge.PROMPT_PATH, "array", threshold=7)
    with pytest.raises(FileExistsError):
        cli.main(["freeze", *args, "--mode", "array"])
