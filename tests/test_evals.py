import json
import re
from datetime import date
from pathlib import Path

import pytest

from navigator.loop.evals import EvalInputMissing, TopicMismatch, ViewLeak, eval_run, improver_view, missed_key_papers
from navigator.loop.regress import SuiteResult
from navigator.loop.trace import StageTrace
from navigator.topics.loader import KEY_PAPERS_PATH, KeyPapersNotReviewed, load_key_papers, load_split
from navigator.types import Gap, StageScores

ROOT = Path(__file__).resolve().parents[1]


def st(stage, outputs=None, calls=(), cost=0.0, topic="ML01"):
    return StageTrace(stage=stage, inputs={"topic": topic}, outputs=outputs or {"files": []}, tool_calls=list(calls), cost_usd=cost)


SHORTLIST = [
    {"paper_id": "arxiv:1502.03167", "title": "Batch Normalization", "doi": None, "arxiv_id": None},
    {"paper_id": "https://openalex.org/W1", "title": "Dropout: A Simple Way", "doi": "https://doi.org/10.5555/X1",
     "arxiv_id": None},
    {"paper_id": "https://openalex.org/W2", "title": "Some Paper", "doi": "10.48550/arXiv.1409.2329",
     "arxiv_id": None},
]


def trace(shortlist=SHORTLIST, topic="ML01"):
    return [st(4, calls=[{"kind": "search", "cost_usd": 0.0}], topic=topic),
            st(5, {"files": ["shortlist.jsonl"], "shortlist": shortlist},
               calls=[{"kind": "llm", "cost_usd": 0.0123}], cost=0.0123, topic=topic),
            st(8, calls=[{"kind": "llm", "cost_usd": 0.02}], cost=0.02, topic=topic)]


GAPS = [Gap(text="gap one", rank=1), Gap(text="gap two", rank=2)]
KEYS = ["arxiv:1502.03167v2", "doi:10.5555/x1", "arxiv:1409.2329", "arxiv:9999.00001"]


def test_screening_recall_computed():
    s = eval_run(trace(), GAPS, KEYS, [True, False])
    assert s.screening_recall == 0.75  # version suffix, DOI case/URL form and arXiv DOI all match
    assert s.false_gap_rate == 0.5 and s.n_gaps == 2
    assert missed_key_papers(trace(), KEYS) == ["arxiv:9999.00001"]


def test_screening_recall_missing_stage5_raises():
    with pytest.raises(EvalInputMissing):
        eval_run([st(4), st(8)], GAPS, KEYS, [False, False])
    with pytest.raises(EvalInputMissing):  # stage 5 ran but its shortlist was not recorded
        eval_run([st(5, {"files": []})], GAPS, KEYS, [False, False])


def test_false_gap_flags_length_must_match_gaps():
    with pytest.raises(ValueError):
        eval_run(trace(), GAPS, KEYS, [True])
    with pytest.raises(ValueError):
        eval_run(trace(), GAPS, KEYS, [True, False], specific_flags=[True])


def test_specific_rate_none_when_not_provided():
    assert eval_run(trace(), GAPS, KEYS, [False, False]).specific_rate is None
    assert eval_run(trace(), GAPS, KEYS, [False, False], specific_flags=[True, False]).specific_rate == 0.5
    empty = eval_run(trace(), [], KEYS, [])
    assert empty.false_gap_rate == 0.0 and empty.n_gaps == 0


def scores(**kw):
    return StageScores(**{"screening_recall": 0.75, "false_gap_rate": 0.5, "specific_rate": 0.5, "n_gaps": 2, **kw})


def view(**kw):
    return improver_view(kw.pop("s", scores()), kw.pop("trace", trace()), topic_id=kw.pop("topic_id", "ML01"),
                         missed_keys=kw.pop("missed", ["arxiv:9999.00001"]),
                         false_gaps=kw.pop("false_gaps", [(1, "gap one", None)]), **kw)


def test_improver_view_contains_no_scores():
    v = view()
    assert "judge" not in v.lower()
    assert not re.search(r"score\w*\W{0,3}\d", v, re.I)
    no_ids_or_usd = re.sub(r"USD \d+\.\d+|(arxiv|doi):\S+", "", v)
    assert not re.search(r"\d+\.\d+", no_ids_or_usd)  # recall, rates: never shown as numbers
    assert "USD 0.0123" in v
    for bad in [(1, "the judge said so", None), (1, "gap scored 7.5 points", None), (1, "x", "score: 9")]:
        with pytest.raises(ViewLeak):
            view(false_gaps=[bad])


def test_improver_view_refuses_test_and_dry_topics():
    sp = load_split()
    for t in [sp.test[0], sp.dry[0], "NOPE"]:
        with pytest.raises(ViewLeak):
            view(topic_id=t, trace=trace(topic=t))


def test_improver_view_includes_missed_key_papers_and_false_gaps():
    v = view(false_gaps=[(2, "gap two", None)])
    assert "arxiv:9999.00001" in v and "gap two" in v
    assert "stage 5" in v and "tool calls 1" in v
    assert "1 of 2 gaps" in v  # specificity note from specific_rate 0.5
    assert "specific" not in view(s=scores(specific_rate=None)).split("stage 8")[-1].lower()


def test_improver_view_pre_T_evidence_title_allowed():
    v = view(false_gaps=[(1, "gap one", "Dropout: A Simple Way to Prevent Overfitting")])
    assert "Dropout: A Simple Way to Prevent Overfitting" in v


def test_eval_module_does_not_import_judge():
    for f in ["navigator/loop/evals.py", "navigator/loop/regress.py"]:
        src = (ROOT / f).read_text()
        assert not re.search(r"navigator\.scoring|from \.\.scoring|import judge|import metrics", src), f


def test_key_papers_only_dev_topics():
    d = json.loads(KEY_PAPERS_PATH.read_text())
    T = date.fromisoformat(d["T"])
    assert set(d["topics"]) <= set(load_split().dev)
    for tid, v in d["topics"].items():
        assert len(v["papers"]) == 10, tid
        assert all(date.fromisoformat(p["publication_date"]) < T for p in v["papers"])
        assert len({p["key"] for p in v["papers"]}) == 10


def test_key_papers_not_reviewed_raises(tmp_path):
    d = json.loads(KEY_PAPERS_PATH.read_text())
    assert d["status"] == "proposed" and d["reviewed_by"] is None  # team has not reviewed yet
    with pytest.raises(KeyPapersNotReviewed):
        load_key_papers("ML01")
    p = tmp_path / "k.json"
    p.write_text(json.dumps({**d, "status": "reviewed", "reviewed_by": "x"}))
    assert len(load_key_papers("ML01", path=p)) == 10


def test_key_papers_proposed_allowed_with_flag():
    keys = load_key_papers("ML01", allow_proposed=True)
    assert len(keys) == 10 and all(re.match(r"(doi|arxiv):", k["key"]) and k["title"] for k in keys)


# ---- review fixes I1, I2, I3, M1, M2, M7 ----

def test_improver_view_refuses_trace_from_other_topic():
    with pytest.raises(TopicMismatch):
        view(trace=trace(topic="ML04"))
    assert "ML01" in view(trace=trace(topic="Dropout regularization for neural networks"))  # area resolves to id
    for bad in [trace()[:2] + [st(8, topic=None)], [], trace(topic="not a topic")]:
        with pytest.raises(TopicMismatch):
            view(trace=bad)


def test_topic_mismatch_with_test_topic_run_data_refused():
    with pytest.raises(TopicMismatch):
        view(trace=trace(topic=load_split().test[0]))


def kp(**kw):
    return {"key": kw.get("key", "doi:10.1/journal"), "doi": kw.get("doi"), "arxiv_id": kw.get("arxiv_id"),
            "title": kw.get("title", "Unrelated Title")}


def test_key_paper_kept_when_only_arxiv_id_matches():
    k = kp(doi="10.1/journal", arxiv_id="1409.2329v3")
    assert missed_key_papers(trace(), [k]) == []


def test_key_paper_kept_when_only_doi_matches():
    k = kp(key="arxiv:0000.00000", doi="https://doi.org/10.5555/X1", arxiv_id="0000.00000")
    assert missed_key_papers(trace(), [k]) == []


def test_key_paper_kept_by_normalised_title_fallback():
    k = kp(doi="10.1/none", title="batch   normalization!")
    assert missed_key_papers(trace(), [k]) == []


def test_key_paper_missing_when_no_key_matches():
    k = kp(doi="10.1/none", arxiv_id="0000.00000")
    assert missed_key_papers(trace(), [k]) == ["doi:10.1/journal"]
    assert eval_run(trace(), GAPS, [k, "arxiv:1409.2329"], [False, False]).screening_recall == 0.5


def test_view_refuses_score_like_text_in_gap_text():
    for text in ["gap scored 9", "gap score USD 9.50", "see doi:0.87"]:
        with pytest.raises(ViewLeak):
            view(false_gaps=[(1, text, None)])


def test_view_refuses_decimal_in_title_but_allows_version_like_ids_in_missed_keys():
    with pytest.raises(ViewLeak):
        view(false_gaps=[(1, "gap", "Title 0.87")])
    v = view(missed=["arxiv:1502.03167v2", "doi:10.1145/3065386"])
    assert "arxiv:1502.03167v2" in v and "doi:10.1145/3065386" in v


def test_missed_keys_must_be_ids():
    for bad in ["doi:0.87", "score 9", "Batch Normalization", "arxiv:", "doi:10.1/x judge"]:
        with pytest.raises(ValueError):
            view(missed=[bad])


def test_generated_cost_lines_still_allowed():
    v = view(missed=[], false_gaps=[])
    assert "stage 5: tool calls 1, cost USD 0.0123" in v and "stage 8: tool calls 1, cost USD 0.0200" in v


def test_false_gaps_printed_in_rank_order():
    v = view(false_gaps=[(3, "gap c", None), (1, "gap a", None), (2, "gap b", None)])  # caller order: confidence
    assert v.index("gap 1: gap a") < v.index("gap 2: gap b") < v.index("gap 3: gap c")


def test_improver_view_refuses_suite_result():
    sr = SuiteResult(passed=False, failed=["x"], n_cases=1, details_scoring_side={"x": "judge said 9.5"})
    with pytest.raises(TypeError):
        improver_view(sr, trace(), topic_id="ML01")
    with pytest.raises(TypeError):
        improver_view(scores(), trace(), topic_id="ML01", suite=sr)


def test_improver_view_allowed_topics_admits_dry_but_never_test():
    from navigator.topics.loader import allowed_topic_set
    sp = load_split()
    d = sp.dry[0]
    v = view(topic_id=d, trace=trace(topic=d), allowed_topics=allowed_topic_set(True))
    assert f"topic {d}" in v
    with pytest.raises(ViewLeak):  # dev-only allowed set still refuses a dry topic
        view(topic_id=d, trace=trace(topic=d), allowed_topics=allowed_topic_set(False))
    for bad in (frozenset({sp.test[0]}), frozenset(sp.dev) | {sp.test[0]}, frozenset({"NOPE"})):
        with pytest.raises(ViewLeak):  # no test id (or unknown id) can be added through the argument
            view(topic_id=sp.test[0], trace=trace(topic=sp.test[0]), allowed_topics=bad)
        with pytest.raises(ViewLeak):
            view(allowed_topics=bad)


def test_eval_run_without_key_papers_gives_recall_none_only_when_allowed():
    s = eval_run(trace(), GAPS, [], [False, False], missing_key_papers_ok=True)
    assert s.screening_recall is None and s.n_gaps == 2
    with pytest.raises(EvalInputMissing):
        eval_run(trace(), GAPS, [], [False, False])
