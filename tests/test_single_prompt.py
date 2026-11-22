import json
from datetime import date

import pytest

from navigator.llm import Completion
from navigator.systems.arc_runner import GapParseError, LeakRisk
from navigator.systems.single_prompt import run_S
from navigator.types import Paper


class FakeLLM:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    def complete(self, system, user, **kw):
        self.calls.append((system, user, kw))
        return Completion(text=self.texts.pop(0), input_tokens=1, output_tokens=1, cost_usd=0.0)


def paper(i, pub=date(2020, 1, 1), abstract="abs"):
    return Paper(id=f"p{i:03d}", title=f"Title number {i:03d}", abstract=abstract, published=pub, source="t")


def gaps_json(*texts):
    return json.dumps({"gaps": [{"rank": i, "text": t} for i, t in enumerate(texts, 1)]})


def test_parses_10_gaps():
    llm = FakeLLM(gaps_json(*[f"gap {i}" for i in range(12)]))
    g = run_S("topic", [paper(1)], llm)
    assert [x.rank for x in g] == list(range(1, 11)) and g[0].text == "gap 0"


def test_malformed_json_retries_once_then_raises():
    llm = FakeLLM("not json", "still not json")
    with pytest.raises(GapParseError):
        run_S("topic", [paper(1)], llm)
    assert len(llm.calls) == 2


def test_malformed_then_repaired():
    llm = FakeLLM("bad", gaps_json("a"))
    assert [g.text for g in run_S("topic", [paper(1)], llm)] == ["a"]
    assert len(llm.calls) == 2


def test_uses_only_given_papers():
    llm = FakeLLM(gaps_json("a"))
    run_S("my topic", [paper(1), paper(2)], llm)
    user = llm.calls[0][1]
    assert "my topic" in user and "Title number 001" in user and "Title number 002" in user
    assert "Title number 003" not in user
    assert "ARC" not in llm.calls[0][0]


def test_fewer_than_10_not_padded():
    assert len(run_S("t", [paper(1)], FakeLLM(gaps_json("a", "b", "c")))) == 3


def test_duplicates_and_empty_dropped():
    g = run_S("t", [paper(1)], FakeLLM(gaps_json("a", " A ", "", "b")))
    assert [x.text for x in g] == ["a", "b"] and [x.rank for x in g] == [1, 2]


def test_post_T_paper_raises_leak_risk():
    llm = FakeLLM(gaps_json("a"))
    with pytest.raises(LeakRisk):
        run_S("t", [paper(1), paper(2, pub=date(2099, 1, 1))], llm)
    assert llm.calls == []


def test_paper_list_truncated_deterministically():
    ps = [paper(i, abstract="x" * 50) for i in (5, 3, 9, 1)]
    a, b = FakeLLM(gaps_json("a")), FakeLLM(gaps_json("a"))
    run_S("t", ps, a, max_papers=2, abstract_chars=10)
    run_S("t", list(reversed(ps)), b, max_papers=2, abstract_chars=10)
    u = a.calls[0][1]
    assert u == b.calls[0][1]
    assert "001" in u and "003" in u and "005" not in u and "x" * 11 not in u and "x" * 10 in u


def test_makes_exactly_one_call_when_json_valid():
    llm = FakeLLM(gaps_json("a"))
    run_S("t", [paper(1)], llm)
    assert len(llm.calls) == 1 and llm.calls[0][2]["tag"] == "S"
    assert llm.calls[0][2]["params"]["response_format"] == {"type": "json_object"}
