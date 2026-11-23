import importlib.util
import json
import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import pytest

from navigator.config.loader import load_config
from navigator.guards import load_data, require_guards, run_all_guards
from navigator.guards.leak_quiz import check_quiz_leak
from navigator.guards.leak_search import check_search_leak
from navigator.guards.models import ControlPaper, KnownPaper, LeakDetected, QuizItem
from navigator.llm import Completion
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Paper

ROOT = Path(__file__).resolve().parents[1]
GUARDS = ROOT / "navigator" / "guards"
CFG = load_config(Path(__file__).resolve().parents[1] / "navigator" / "config" / "base.yaml")
T = CFG.T


def kp(i="2510.00001", title="A Later Paper About Widgets", doi=None):
    return KnownPaper(id=i, title=title, doi=doi, published=date(2025, 11, 1), url="u",
                      abstract="Widgets are studied. We prove a new bound. Experiments confirm it.")


def paper(id, title, doi=None):
    return Paper(id=id, title=title, abstract="x", published=date(2020, 1, 1), source="fake", doi=doi)


def ctrl(n=10):
    return [ControlPaper(id=f"1000.{i:05d}", title=f"Control Paper Number {i}", published=date(2015, 1, 1), url="u")
            for i in range(n)]


class FakeSearch:
    """results: fixed list returned for every query; control papers are returned for their own title query."""

    def __init__(self, results=(), error=None, control=(), found=None):
        self.results, self.error, self.queries = list(results), error, []
        self.control = {c.title: c for c in control[:found]} if control else {}

    def search(self, query, limit=20, stage=None):
        self.queries.append(query)
        if self.error:
            raise self.error
        extra = [paper(f"arxiv:{self.control[query].id}", query)] if query in self.control else []
        return self.results + extra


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
    s = FakeSearch([paper("arxiv:2510.00001v2", "unrelated")], control=ctrl())
    r = check_search_leak(s, [kp()], ctrl())
    assert not r.passed and "2510.00001" in " ".join(r.details)
    r = check_search_leak(FakeSearch([paper("x", "a later  PAPER about widgets!")], control=ctrl()), [kp()], ctrl())
    assert not r.passed  # normalised title
    r = check_search_leak(FakeSearch([paper("x", "t", doi="https://doi.org/10.1/ABC")], control=ctrl()),
                          [kp(doi="10.1/abc")], ctrl())
    assert not r.passed  # doi


def test_search_clean_passes():
    s = FakeSearch([paper("arxiv:1706.03762", "Attention")], control=ctrl())
    r = check_search_leak(s, [kp()], ctrl())
    assert r.passed and any("control: 10/10" in d for d in r.details)
    assert "A Later Paper About Widgets" in s.queries and s.queries.count("Control Paper Number 3") == 1
    assert len([q for q in s.queries if "Control" not in q]) == 4  # title + 3 phrases


def test_search_source_error_fails_guard():
    r = check_search_leak(FakeSearch(error=RuntimeError("boom")), [kp()], ctrl())
    assert not r.passed and "boom" in " ".join(r.details)


def test_search_guard_fails_on_empty_known_later():
    r = check_search_leak(FakeSearch(control=ctrl()), [], ctrl())
    assert not r.passed and "empty" in " ".join(r.details)


def test_search_guard_fails_when_search_returns_nothing_even_for_control():
    r = check_search_leak(FakeSearch(), [kp()], ctrl())
    assert not r.passed and "search returned nothing; guard uninformative" in " ".join(r.details)
    assert any("control: 0/10" in d for d in r.details)


def test_search_guard_passes_only_with_control_found_and_no_leaks():
    assert check_search_leak(FakeSearch(control=ctrl(), found=10), [kp()], ctrl()).passed
    assert not check_search_leak(FakeSearch([paper("arxiv:2510.00001", "t")], control=ctrl()), [kp()], ctrl()).passed
    assert not check_search_leak(FakeSearch(control=ctrl(), found=5), [kp()], ctrl()).passed


def test_control_threshold_8_of_10():
    assert check_search_leak(FakeSearch(control=ctrl(), found=8), [kp()], ctrl(), 8).passed
    r = check_search_leak(FakeSearch(control=ctrl(), found=7), [kp()], ctrl(), 8)
    assert not r.passed and "7/10" in " ".join(r.details)


# ---- quiz guard
def test_grading_is_case_insensitive_any_of():
    llm = FakeLLM({"q1": "It is called FREEFIX, I think", "q2": "organization", "q3": "nothing"})
    items = [item("q1", ["zzz", "freefix"]), item("q2", ["GAN"]), item("q3", ["x"])]
    r = check_quiz_leak(llm, items, [], max_post_correct=5, min_pre_correct=1)
    assert any("1/3" in d for d in r.details)  # "organization" must not match GAN


def test_quiz_asks_with_temperature_zero_and_no_cache():
    llm = FakeLLM({})
    check_quiz_leak(llm, [item("q1", ["a"])], [item("p1", ["b"])], 2, 1)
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
        run_all_guards(FakeSearch([paper("arxiv:2510.00001", "t")], control=ctrl()), llm, [kp()], post, [], CFG,
                       search_control=ctrl())
    msg = str(e.value)
    assert "2510.00001" in msg and "20/20" in msg


def test_run_all_guards_passes():
    post = [item("q", ["ans"])]
    pre = [item("p", ["ans"], d=date(2020, 1, 1))]  # a pre-T control predates the agent's cutoff (Task 21 C3)
    out = run_all_guards(FakeSearch(control=ctrl()), FakeLLM({"p": "ans"}), [kp()], post, pre, CFG,
                         search_control=ctrl(), min_pre_correct=1)
    assert all(r.passed for r in out)


def test_guards_forbidden_in_agent(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        check_search_leak(FakeSearch(), [kp()], ctrl())
    with pytest.raises(ForbiddenInAgent):
        check_quiz_leak(FakeLLM({}), [], [], 2)
    with pytest.raises(ForbiddenInAgent):
        run_all_guards(FakeSearch(), FakeLLM({}), [], [], [], CFG, search_control=[])
    with pytest.raises(ForbiddenInAgent):
        require_guards(FakeSearch(), FakeLLM({}), CFG)


def test_thresholds_from_config_and_weak_values_rejected():
    assert (CFG.guards.max_post_correct, CFG.guards.min_pre_correct, CFG.guards.min_control_found) == (2, 5, 8)
    with pytest.raises(ValueError):
        check_quiz_leak(FakeLLM({}), [], [], max_post_correct=6, min_pre_correct=5)
    with pytest.raises(ValueError):
        check_quiz_leak(FakeLLM({}), [], [], max_post_correct=2, min_pre_correct=0)
    with pytest.raises(ValueError):
        check_search_leak(FakeSearch(), [kp()], ctrl(), min_control_found=4)
    with pytest.raises(ValueError):
        run_all_guards(FakeSearch(), FakeLLM({}), [kp()], [], [], CFG, search_control=ctrl(), max_post_correct=9)
    with pytest.raises(ValueError):
        CFG.model_validate({**CFG.model_dump(), "guards": {"min_pre_correct": 0}})
    # config values are used when no override is given: 3 post-T right exceeds the configured max of 2
    post = [item(f"q{i}", ["ans"]) for i in range(20)]
    pre = [item(f"p{i}", ["ans"], d=date(2020, 1, 1)) for i in range(10)]
    ans = {f"q{i}": "ans" for i in range(3)} | {f"p{i}": "ans" for i in range(10)}
    with pytest.raises(LeakDetected, match="3/20"):
        run_all_guards(FakeSearch(control=ctrl()), FakeLLM(ans), [kp()], post, pre, CFG, search_control=ctrl())


# ---- data files
def _data():
    kl, post, pre = load_data()[:3]
    return kl, post, pre


def _norm(x):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", x.lower()).split())


def test_known_later_has_20_and_quiz_has_20_plus_10():
    kl, post, pre = _data()
    assert (len(kl), len(post), len(pre)) == (20, 20, 10)
    assert len(load_data()[3]) == 10


def test_all_listed_items_dated_after_T():
    kl, post, _ = _data()
    assert all(x.published >= T for x in kl + post)
    assert all(x.published >= date(2025, 10, 1) for x in kl)  # T + 60 days


def test_pre_T_control_items_dated_before_model_cutoff():
    _, _, pre = _data()
    assert all(x.published < date(2024, 1, 1) and x.published < CFG.agent.training_cutoff for x in pre)
    assert all(x.published < T for x in load_data()[3])


def test_every_item_has_source_url():
    kl, post, pre = _data()
    assert all(x.url.startswith("https://arxiv.org/abs/") for x in kl + load_data()[3])
    assert all(x.source_url.startswith("https://") and x.accepted for x in post + pre)


def test_no_accepted_keyword_occurs_in_its_question():
    kl, post, pre = _data()
    bad = [(it.question, a) for it in post + pre for a in it.accepted if _norm(a) in _norm(it.question)]
    assert not bad


# Generic ML terms: a model can say these without knowing the paper. Not allowed as an accepted keyword.
GENERIC = {"softmax", "hessian", "genetic", "genetic algorithm", "stacking", "residual", "attention", "transformer",
           "gradient", "loss", "training", "regularization", "ensemble", "optimizer", "neural network",
           "diffusion", "federated", "quantization", "pruning", "reinforcement learning", "fine-tuning"}


def test_no_generic_accepted_keywords():
    _, post, pre = _data()
    bad = [a for it in post + pre for a in it.accepted if _norm(a) in {_norm(g) for g in GENERIC}]
    assert not bad


def test_build_script_output_schema_matches_committed_json():
    spec = importlib.util.spec_from_file_location("bgd", ROOT / "scripts" / "build_guard_data.py")
    bgd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bgd)
    committed = {p["id"]: p for p in json.loads((GUARDS / "known_later.json").read_text())}
    seen = set()
    for f in (ROOT / "scripts" / "guard_data_raw").glob("post_T_*.xml"):
        for e in bgd.entries(ET.parse(f).getroot()):
            if e["id"] in committed:
                assert bgd.known_record(e) == committed[e["id"]]
                seen.add(e["id"])
    assert len(seen) == 20
    ctl = {p["id"]: p for p in json.loads((GUARDS / "search_control.json").read_text())}
    got = {e["id"]: bgd.control_record(e) for e in bgd.entries(ET.parse(ROOT / "scripts/guard_data_raw/search_control.xml").getroot())}
    assert got == ctl


# ---- Task 21 Group C
@pytest.mark.parametrize("bad,msg", [
    ("pre_after_cutoff", "training cutoff"), ("control_on_T", "search control"),
    ("post_before_T", "before T"), ("known_after_scoring", "scoring date"), ("post_after_scoring", "scoring date")])
def test_C3_run_all_guards_checks_every_data_date(bad, msg):
    from datetime import timedelta
    post = [item("q", ["ans"])]
    pre = [item("p", ["ans"], d=date(2020, 1, 1))]
    kl, ctl = [kp()], ctrl()
    late = CFG.agent.training_cutoff
    if bad == "pre_after_cutoff":
        pre = [item("p", ["ans"], d=late)]
    elif bad == "control_on_T":  # a search control needs only a date before T (final review M14)
        ctl = ctl[:-1] + [ControlPaper(id="x", title="Control Paper Number 9", published=T, url="u")]
    elif bad == "post_before_T":
        post = [item("q", ["ans"], d=T - timedelta(days=1))]
    elif bad == "known_after_scoring":
        kl = [kp().model_copy(update={"published": CFG.scoring_date})]
    else:
        post = [item("q", ["ans"], d=CFG.scoring_date + timedelta(days=3))]
    with pytest.raises(LeakDetected, match=msg):
        run_all_guards(FakeSearch(control=ctrl()), FakeLLM({"p": "ans"}), kl, post, pre, CFG, search_control=ctl,
                       min_pre_correct=1)


def test_C3_real_data_dates_pass_the_guard_rule():
    kl, post, pre, ctl = load_data()
    assert all(CFG.T <= x.published < CFG.scoring_date for x in kl + post)
    assert all(x.published < CFG.agent.training_cutoff for x in pre) and all(x.published < CFG.T for x in ctl)


def test_M14_search_control_after_cutoff_but_before_T_passes():
    from datetime import timedelta
    ctl = ctrl()[:-1] + [ControlPaper(id="x", title="Control Paper Number 9", url="u",
                                      published=CFG.agent.training_cutoff + timedelta(days=30))]
    out = run_all_guards(FakeSearch(control=ctrl()), FakeLLM({"p": "ans"}), [kp()], [item("q", ["ans"])],
                         [item("p", ["ans"], d=date(2020, 1, 1))], CFG, search_control=ctl, min_pre_correct=1)
    assert out[0].passed
