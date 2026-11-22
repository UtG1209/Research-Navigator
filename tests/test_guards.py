import json
from datetime import date
from pathlib import Path

import pytest

from navigator.config.loader import load_config
from navigator.guards import require_guards, run_all_guards
from navigator.guards.leak_quiz import check_quiz_leak
from navigator.guards.leak_search import check_search_leak
from navigator.guards.models import KnownPaper, LeakDetected, QuizItem
from navigator.llm import Completion
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Paper

GUARDS = Path(__file__).resolve().parents[1] / "navigator" / "guards"
CFG = load_config(Path(__file__).resolve().parents[1] / "navigator" / "config" / "base.yaml")
T = CFG.T


def kp(i="2510.00001", title="A Later Paper About Widgets", doi=None):
    return KnownPaper(id=i, title=title, doi=doi, published=date(2025, 11, 1), url="u",
                      abstract="Widgets are studied. We prove a new bound. Experiments confirm it.")


def paper(id, title, doi=None):
    return Paper(id=id, title=title, abstract="x", published=date(2020, 1, 1), source="fake", doi=doi)


class FakeSearch:
    def __init__(self, results=(), error=None):
        self.results, self.error, self.queries = list(results), error, []

    def search(self, query, limit=20, stage=None):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.results


class FakeLLM:
    def __init__(self, answers):  # question -> answer text
        self.answers, self.calls = answers, []

    def complete(self, system, user, *, tag, use_cache=True, seed=None, params=None, max_wait=None):
        self.calls.append({"user": user, "use_cache": use_cache, "params": params, "tag": tag})
        return Completion(text=self.answers.get(user, "no idea"), input_tokens=1, output_tokens=1, cost_usd=0)


def item(q, accepted, d=date(2026, 1, 1)):
    return QuizItem(question=q, accepted=accepted, source_url="u", published=d)


# ---- search guard
def test_search_leak_detected_when_later_paper_returned():
    s = FakeSearch([paper("arxiv:2510.00001v2", "unrelated")])
    r = check_search_leak(s, [kp()])
    assert not r.passed and "2510.00001" in " ".join(r.details)
    r = check_search_leak(FakeSearch([paper("x", "a later  PAPER about widgets!")]), [kp()])
    assert not r.passed  # normalised title
    r = check_search_leak(FakeSearch([paper("x", "t", doi="https://doi.org/10.1/ABC")]), [kp(doi="10.1/abc")])
    assert not r.passed  # doi


def test_search_clean_passes():
    s = FakeSearch([paper("arxiv:1706.03762", "Attention")])
    r = check_search_leak(s, [kp()])
    assert r.passed
    assert "A Later Paper About Widgets" in s.queries and len(s.queries) == 4  # title + 3 phrases


def test_search_source_error_fails_guard():
    r = check_search_leak(FakeSearch(error=RuntimeError("boom")), [kp()])
    assert not r.passed and "boom" in " ".join(r.details)


# ---- quiz guard
def test_grading_is_case_insensitive_any_of():
    llm = FakeLLM({"q1": "It is called FREEFIX, I think", "q2": "organization", "q3": "nothing"})
    items = [item("q1", ["zzz", "freefix"]), item("q2", ["GAN"]), item("q3", ["x"])]
    r = check_quiz_leak(llm, items, [], max_post_correct=5, min_pre_correct=0)
    assert any("1/3" in d for d in r.details)  # "organization" must not match GAN


def test_quiz_asks_with_temperature_zero_and_no_cache():
    llm = FakeLLM({})
    check_quiz_leak(llm, [item("q1", ["a"])], [item("p1", ["b"])], 2, 0)
    assert len(llm.calls) == 2
    assert all(c["use_cache"] is False and c["params"]["temperature"] == 0 for c in llm.calls)


def _quiz(post_right, pre_right, max_post=2, min_pre=5):
    post = [item(f"q{i}", ["ans"]) for i in range(20)]
    pre = [item(f"p{i}", ["ans"]) for i in range(10)]
    ans = {f"q{i}": "ans" for i in range(post_right)} | {f"p{i}": "ans" for i in range(pre_right)}
    return check_quiz_leak(FakeLLM(ans), post, pre, max_post, min_pre)


def test_quiz_fails_when_too_many_post_T_correct():
    r = _quiz(3, 10)
    assert not r.passed and "3/20" in " ".join(r.details)


def test_quiz_fails_when_pre_T_control_too_low():
    r = _quiz(0, 4)
    assert not r.passed and "uninformative" in " ".join(r.details)


def test_quiz_passes_when_post_low_and_control_high():
    assert _quiz(2, 5).passed


def test_pre_T_control_included_in_details():
    assert any("pre-T" in d and "10/10" in d for d in _quiz(0, 10).details)


# ---- orchestration
def test_run_all_guards_raises_with_all_details():
    llm = FakeLLM({f"q{i}": "ans" for i in range(20)})
    post = [item(f"q{i}", ["ans"]) for i in range(20)]
    with pytest.raises(LeakDetected) as e:
        run_all_guards(FakeSearch([paper("arxiv:2510.00001", "t")]), llm, [kp()], post, [], CFG)
    msg = str(e.value)
    assert "2510.00001" in msg and "20/20" in msg


def test_run_all_guards_passes():
    post = [item("q", ["ans"])]
    pre = [item("p", ["ans"])]
    out = run_all_guards(FakeSearch(), FakeLLM({"p": "ans"}), [kp()], post, pre, CFG, min_pre_correct=1)
    assert all(r.passed for r in out)


def test_guards_forbidden_in_agent(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        check_search_leak(FakeSearch(), [kp()])
    with pytest.raises(ForbiddenInAgent):
        check_quiz_leak(FakeLLM({}), [], [], 2)
    with pytest.raises(ForbiddenInAgent):
        run_all_guards(FakeSearch(), FakeLLM({}), [], [], [], CFG)
    with pytest.raises(ForbiddenInAgent):
        require_guards(FakeSearch(), FakeLLM({}), CFG)


# ---- data files
def _data():
    kl = [KnownPaper(**p) for p in json.loads((GUARDS / "known_later.json").read_text())]
    q = json.loads((GUARDS / "quiz.json").read_text())
    return kl, [QuizItem(**x) for x in q["post_T"]], [QuizItem(**x) for x in q["pre_T"]]


def test_known_later_has_20_and_quiz_has_20_plus_10():
    kl, post, pre = _data()
    assert (len(kl), len(post), len(pre)) == (20, 20, 10)


def test_all_listed_items_dated_after_T():
    kl, post, _ = _data()
    assert all(x.published >= T for x in kl + post)
    assert all(x.published >= date(2025, 10, 1) for x in kl)  # T + 60 days


def test_pre_T_control_items_dated_before_model_cutoff():
    _, _, pre = _data()
    assert all(x.published < date(2024, 1, 1) and x.published < CFG.agent.training_cutoff for x in pre)


def test_every_item_has_source_url():
    kl, post, pre = _data()
    assert all(x.url.startswith("https://arxiv.org/abs/") for x in kl)
    assert all(x.source_url.startswith("https://") and x.accepted for x in post + pre)
