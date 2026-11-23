"""Pydantic output schemas and gap-list constrained decoding (Task 22)."""
import json

import pytest
import yaml
from pydantic import ValidationError

from navigator.config.loader import ModelSpec
from navigator.llm import Completion
from navigator.schemas import (MARKER, Gap, GapList, JudgeScores, parse_gap_list, schema_for, strip_marker)
from navigator.systems.arc_runner import GapParseError

LONG = "a gap stated in enough words"


def gl(*texts, ranks=None):
    ranks = ranks or range(1, len(texts) + 1)
    return {"gaps": [{"rank": r, "text": t} for r, t in zip(ranks, texts)]}


# ---- models

def test_valid_gap_list_and_text_is_stripped():
    g = GapList.model_validate(gl("  " + LONG + "  ", "second gap text here"))
    assert [x.text for x in g.gaps] == [LONG, "second gap text here"] and [x.rank for x in g.gaps] == [1, 2]


def test_empty_list_is_valid():
    assert GapList.model_validate({"gaps": []}).gaps == []


def test_too_many_gaps_refused():
    with pytest.raises(ValidationError, match="10"):
        GapList.model_validate(gl(*[f"{LONG} {i}" for i in range(11)]))


def test_ten_gaps_accepted():
    assert len(GapList.model_validate(gl(*[f"{LONG} {i}" for i in range(10)])).gaps) == 10


def test_duplicate_ranks_refused():
    with pytest.raises(ValidationError, match="unique"):
        GapList.model_validate(gl(LONG, LONG + " two", ranks=[1, 1]))


@pytest.mark.parametrize("text", ["", "        ", "short", "x" * 601])
def test_bad_text_refused(text):
    with pytest.raises(ValidationError):
        Gap(rank=1, text=text)


@pytest.mark.parametrize("rank", [0, -1])
def test_rank_below_1_refused(rank):
    with pytest.raises(ValidationError):
        Gap(rank=rank, text=LONG)


def test_rank_must_be_int():
    with pytest.raises(ValidationError):
        Gap(rank="first", text=LONG)


def test_judge_scores_1_to_10():
    assert JudgeScores(scores={"novelty": 1, "specificity": 10}).scores["specificity"] == 10
    for bad in (0, 11):
        with pytest.raises(ValidationError):
            JudgeScores(scores={"novelty": bad})


# ---- schema_for

def _refs(o):
    if isinstance(o, dict):
        return any(k in ("$ref", "$defs") for k in o) or any(_refs(v) for v in o.values())
    if isinstance(o, list):
        return any(_refs(v) for v in o)
    return False


def test_schema_for_gap_list_has_no_refs_and_the_spike_shape():
    s = schema_for(GapList)
    assert GapList.model_json_schema().get("$defs")  # pydantic's own form does use refs, so inlining is needed
    assert not _refs(s)
    gaps = s["properties"]["gaps"]
    assert s["type"] == "object" and "gaps" in s["required"]
    assert gaps["type"] == "array" and gaps["maxItems"] == 10
    item = gaps["items"]
    assert item["type"] == "object" and set(item["required"]) == {"rank", "text"}
    assert item["properties"]["rank"]["type"] == "integer" and item["properties"]["text"]["type"] == "string"
    json.dumps(s)  # serialisable as Ollama's format field


def test_schema_for_judge_scores_has_no_refs():
    assert not _refs(schema_for(JudgeScores))


# ---- parse_gap_list

def test_parse_gap_list_accepts_object_array_and_fenced():
    body = gl(LONG)
    assert parse_gap_list(json.dumps(body)).gaps[0].text == LONG
    assert parse_gap_list(json.dumps(body["gaps"])).gaps[0].text == LONG
    assert parse_gap_list("Here:\n```json\n" + json.dumps(body) + "\n```").gaps[0].rank == 1


@pytest.mark.parametrize("text", ["not json", json.dumps(gl("tiny")), json.dumps(gl(LONG, LONG + "!", ranks=[2, 2])),
                                  json.dumps({"other": 1})])
def test_parse_gap_list_failure_is_gap_parse_error(text):
    with pytest.raises(GapParseError):
        parse_gap_list(text)


# ---- marker

def test_strip_marker_removes_only_the_marker_line():
    assert strip_marker(f"A\n{MARKER}\nB\n") == ("A\nB\n", True)
    assert strip_marker(f"{MARKER}\nA") == ("A", True)
    assert strip_marker("A\nB\n") == ("A\nB\n", False)
    assert strip_marker(f"A {MARKER} inline") == (f"A {MARKER} inline", False)  # only a line of its own


def test_marker_in_frozen_stage8_and_S_prompts_and_stripping_restores_the_old_text():
    from navigator.systems import arc_runner, single_prompt
    base = yaml.safe_load(arc_runner.BASE_PROMPTS.read_text())["sub_prompts"]["hypothesis_synthesize"]["user"]
    assert MARKER in base.splitlines() and MARKER in single_prompt.SYSTEM.splitlines()
    stripped, found = strip_marker(base)
    assert found and MARKER not in stripped and stripped.startswith("Below are ideas generated")
    s_stripped, found = strip_marker(single_prompt.SYSTEM)
    assert found and s_stripped.startswith("# single_prompt v1 (frozen)") and MARKER not in s_stripped


# ---- run_S passes the schema only for ollama

class SpecLLM:
    def __init__(self, provider, *texts):
        self.spec = ModelSpec(provider=provider, model="m", training_cutoff=None, training_cutoff_documented=False) \
            if provider == "ollama" else ModelSpec(provider=provider, model="m", training_cutoff="2024-01-01")
        self.texts, self.calls = list(texts), []

    def complete(self, system, user, **kw):
        self.calls.append((system, user, kw))
        return Completion(text=self.texts.pop(0), input_tokens=1, output_tokens=1, cost_usd=0.0)


def _run_S(llm):
    from datetime import date

    from navigator.config.loader import load_config
    from navigator.systems.factory import ROOT
    from navigator.systems.single_prompt import run_S
    from navigator.types import Paper
    cfg = load_config(ROOT / "navigator/config/base.yaml")
    p = Paper(id="p1", title="T", abstract="a", published=date(2020, 1, 1), source="t")
    return run_S("topic", [p], llm, cfg=cfg)


def test_run_S_passes_gap_list_schema_for_ollama_on_both_calls():
    llm = SpecLLM("ollama", json.dumps(gl("tiny")), json.dumps(gl(LONG)))  # first fails pydantic, repair passes
    gaps = _run_S(llm)
    assert [g.text for g in gaps] == [LONG] and len(llm.calls) == 2
    want = {"type": "json_schema", "json_schema": {"name": "gap_list", "schema": schema_for(GapList)}}
    assert all(kw["params"]["response_format"] == want for _, _, kw in llm.calls)
    assert all(kw["params"]["temperature"] == 0.7 for _, _, kw in llm.calls)
    assert MARKER not in llm.calls[0][0]


def test_run_S_ollama_validation_failure_twice_raises():
    llm = SpecLLM("ollama", json.dumps(gl("tiny")), json.dumps(gl("tiny2")))
    with pytest.raises(GapParseError):
        _run_S(llm)
    assert len(llm.calls) == 2


@pytest.mark.parametrize("provider", ["groq", "anthropic"])
def test_run_S_other_providers_keep_json_object_and_old_parser(provider):
    llm = SpecLLM(provider, json.dumps(gl("tiny")))  # short text: fine for the old parser, no pydantic step
    assert [g.text for g in _run_S(llm)] == ["tiny"] and len(llm.calls) == 1
    assert llm.calls[0][2]["params"] == {"response_format": {"type": "json_object"}, "temperature": 0.7}
    assert MARKER not in llm.calls[0][0]


def test_run_S_system_text_sent_is_the_pre_marker_prompt():
    from navigator.systems import single_prompt
    llm = SpecLLM("groq", json.dumps(gl(LONG)))
    _run_S(llm)
    assert llm.calls[0][0] == strip_marker(single_prompt.SYSTEM)[0]


# ---- ARC stage-8 parse on ollama gets the same extra validation

def test_arc_parse_checked_validates_only_for_ollama():
    from navigator.systems.arc_runner import parse_checked
    short = json.dumps(gl("tiny")["gaps"])
    assert [g.text for g in parse_checked(short, "groq")[0]] == ["tiny"]
    with pytest.raises(GapParseError):
        parse_checked(short, "ollama")
    assert [g.text for g in parse_checked(json.dumps(gl(LONG)), "ollama")[0]] == [LONG]



# ---- Task 22 review I4: Ollama gets the spike-verified shape plus maxItems only

def test_ollama_schema_is_spike_shape_with_max_items_only():
    assert schema_for(GapList) == {
        "type": "object", "required": ["gaps"],
        "properties": {"gaps": {"type": "array", "maxItems": 10, "items": {
            "type": "object", "required": ["rank", "text"],
            "properties": {"rank": {"type": "integer"}, "text": {"type": "string"}}}}}}


def test_schema_for_keeps_property_names_that_look_like_dropped_keywords():
    from pydantic import BaseModel

    class Odd(BaseModel):
        title: str
        minimum: int
    s = schema_for(Odd)
    assert set(s["properties"]) == {"title", "minimum"} and s["properties"]["title"] == {"type": "string"}


def test_pydantic_still_enforces_min_and_max_text_length():
    with pytest.raises(ValidationError):
        Gap(rank=1, text="seven c")  # 7 characters
    with pytest.raises(ValidationError):
        Gap(rank=1, text="y" * 601)
    with pytest.raises(ValidationError):
        Gap(rank=0, text=LONG)
    assert Gap(rank=1, text="y" * 600).text == "y" * 600 and Gap(rank=1, text="8 chars!").rank == 1
    with pytest.raises(GapParseError):
        parse_gap_list(json.dumps({"gaps": [{"rank": 1, "text": "z" * 601}]}))
