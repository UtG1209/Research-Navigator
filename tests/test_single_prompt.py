import json
from datetime import date
from pathlib import Path

import pytest

from navigator.config.loader import load_config
from navigator.llm import Completion
from navigator.systems.arc_runner import GapParseError, LeakRisk
from navigator.systems.single_prompt import run_S
from navigator.types import Paper

CFG = load_config(Path(__file__).resolve().parents[1] / "navigator/config/base.yaml")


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
    g = run_S("topic", [paper(1)], llm, cfg=CFG)
    assert [x.rank for x in g] == list(range(1, 11)) and g[0].text == "gap 0"


def test_malformed_json_retries_once_then_raises():
    llm = FakeLLM("not json", "still not json")
    with pytest.raises(GapParseError):
        run_S("topic", [paper(1)], llm, cfg=CFG)
    assert len(llm.calls) == 2


def test_malformed_then_repaired():
    llm = FakeLLM("bad", gaps_json("a"))
    assert [g.text for g in run_S("topic", [paper(1)], llm, cfg=CFG)] == ["a"]
    assert len(llm.calls) == 2


def _titles(user):
    import re
    return re.findall(r"^Title: (.*)$", user, re.M)


def test_uses_only_given_papers():
    llm = FakeLLM(gaps_json("a"), gaps_json("b"))
    run_S("other topic", [paper(3), paper(4)], llm, cfg=CFG)  # an earlier call must not leak into the next prompt
    run_S("my topic", [paper(1), paper(2)], llm, cfg=CFG)
    user = llm.calls[1][1]
    assert "my topic" in user and "other topic" not in user
    assert _titles(user) == ["Title number 001", "Title number 002"]  # exactly the given papers, nothing else
    assert "Title number 003" not in user and "Title number 004" not in user
    assert "ARC" not in llm.calls[1][0]


def test_fewer_than_10_not_padded():
    assert len(run_S("t", [paper(1)], FakeLLM(gaps_json("a", "b", "c")), cfg=CFG)) == 3


def test_duplicates_and_empty_dropped():
    g = run_S("t", [paper(1)], FakeLLM(gaps_json("a", " A ", "", "b")), cfg=CFG)
    assert [x.text for x in g] == ["a", "b"] and [x.rank for x in g] == [1, 2]


def test_post_T_paper_raises_leak_risk():
    llm = FakeLLM(gaps_json("a"))
    with pytest.raises(LeakRisk):
        run_S("t", [paper(1), paper(2, pub=date(2099, 1, 1))], llm, cfg=CFG)
    assert llm.calls == []


def test_paper_list_truncated_deterministically():
    ps = [paper(i, abstract="x" * 50) for i in (5, 3, 9, 1)]
    a, b = FakeLLM(gaps_json("a")), FakeLLM(gaps_json("a"))
    run_S("t", ps, a, max_papers=2, abstract_chars=10, cfg=CFG)
    run_S("t", list(reversed(ps)), b, max_papers=2, abstract_chars=10, cfg=CFG)
    u = a.calls[0][1]
    assert u == b.calls[0][1]
    assert "001" in u and "003" in u and "005" not in u and "x" * 11 not in u and "x" * 10 in u


def test_makes_exactly_one_call_when_json_valid():
    llm = FakeLLM(gaps_json("a"))
    run_S("t", [paper(1)], llm, cfg=CFG)
    assert len(llm.calls) == 1 and llm.calls[0][2]["tag"] == "S"
    assert llm.calls[0][2]["params"]["response_format"] == {"type": "json_object"}


# ---------------- Task 21 Group C ----------------

def test_C4_paper_dated_exactly_T_is_refused():
    llm = FakeLLM(gaps_json("a"))
    with pytest.raises(LeakRisk):
        run_S("t", [paper(1), paper(2, pub=CFG.T)], llm, cfg=CFG)
    assert llm.calls == []
    from datetime import timedelta
    run_S("t", [paper(1, pub=CFG.T - timedelta(days=1))], llm, cfg=CFG)  # the day before T is allowed
    assert len(llm.calls) == 1


def test_C4_run_S_requires_cfg_and_uses_its_T():
    import inspect
    with pytest.raises(TypeError):
        run_S("t", [paper(1)], FakeLLM(gaps_json("a")))  # no silent reload of base.yaml
    assert inspect.signature(run_S).parameters["cfg"].default is inspect.Parameter.empty
    early = CFG.model_copy(update={"T": date(2019, 6, 1)})
    with pytest.raises(LeakRisk):  # the T of the cfg passed in, not base.yaml's
        run_S("t", [paper(1)], FakeLLM(gaps_json("a")), cfg=early)


def test_C4_repair_call_uses_same_sampling_params_and_seed():
    llm = FakeLLM("bad", gaps_json("a"))
    run_S("t", [paper(1)], llm, cfg=CFG, seed=7)
    first, repair = llm.calls[0][2], llm.calls[1][2]
    assert repair["params"] == first["params"] and repair["seed"] == first["seed"] == 7
    assert repair["use_cache"] is False  # documented difference: a repair is never served from the cache


# ---- fix wave: S's prompt size is configurable; on ollama an overflow raises (D88)

def test_single_prompt_caps_configurable_and_validated(tmp_path):
    import yaml as _y
    from pydantic import ValidationError

    from navigator.config.loader import SinglePromptConfig
    assert (CFG.single_prompt.max_papers, CFG.single_prompt.abstract_chars) == (60, 1200)
    assert SinglePromptConfig().max_papers == 60
    for bad in ({"max_papers": 0}, {"max_papers": 201}, {"abstract_chars": 199}, {"abstract_chars": 4001}):
        with pytest.raises(ValidationError):
            SinglePromptConfig(**bad)
    SinglePromptConfig(max_papers=1, abstract_chars=200)
    SinglePromptConfig(max_papers=200, abstract_chars=4000)
    cfg = CFG.model_copy(update={"single_prompt": SinglePromptConfig(max_papers=2, abstract_chars=200)})
    llm = FakeLLM(gaps_json("a"))
    run_S("t", [paper(i, abstract="z" * 500) for i in range(5)], llm, cfg=cfg)
    user = llm.calls[0][1]
    assert len(_titles(user)) == 2 and "z" * 200 in user and "z" * 201 not in user
    d = _y.safe_load((Path(__file__).resolve().parents[1] / "navigator/config/base.yaml").read_text())
    assert d["single_prompt"] == {"max_papers": 60, "abstract_chars": 1200}


class OllamaFake(FakeLLM):
    from navigator.config.loader import ModelSpec as _MS
    spec = _MS(provider="ollama", model="qwen3:8b", training_cutoff=None, training_cutoff_documented=False)


def test_run_S_ollama_overflow_raises_not_truncates():
    from navigator.llm import PromptTooLong
    papers = [paper(i, abstract="word " * 240) for i in range(60)]  # 60 x 1200 chars: far over 16384 tokens
    llm = OllamaFake(gaps_json("a gap stated in enough words"))
    with pytest.raises(PromptTooLong, match="single_prompt"):
        run_S("t", papers, llm, cfg=CFG)
    assert llm.calls == []  # no call, and no silently dropped papers
    from navigator.config.loader import SinglePromptConfig
    small = CFG.model_copy(update={"single_prompt": SinglePromptConfig(max_papers=25, abstract_chars=800)})
    assert run_S("t", papers, llm, cfg=small)[0].text == "a gap stated in enough words"
    assert len(_titles(llm.calls[0][1])) == 25


def test_run_S_default_caps_unchanged_for_other_providers():
    papers = [paper(i, abstract="word " * 240) for i in range(70)]
    llm = FakeLLM(gaps_json("a"))  # no ollama spec: no size check, the old 60 x 1200 caps
    run_S("t", papers, llm, cfg=CFG)
    user = llm.calls[0][1]
    assert len(_titles(user)) == 60 and ("word " * 240)[:1200] in user
