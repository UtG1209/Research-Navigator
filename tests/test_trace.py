from navigator.loop.trace import Tracer, emit_tool_call, load_trace
from navigator.llm import Completion


def test_record_then_load_roundtrip(tmp_path):
    Tracer(tmp_path).record(3, {"q": "x"}, {"gaps": ["a"]}, [{"kind": "search", "n": 2}], 0.25)
    [t] = load_trace(tmp_path)
    assert (t.stage, t.inputs, t.outputs, t.tool_calls, t.cost_usd) == (
        3, {"q": "x"}, {"gaps": ["a"]}, [{"kind": "search", "n": 2}], 0.25)


def test_append_only_not_overwritten(tmp_path):
    Tracer(tmp_path).record(1, "a", "b", [], 0.0)
    Tracer(tmp_path).record(2, "c", "d", [], 0.0)
    assert [t.stage for t in load_trace(tmp_path)] == [1, 2]
    assert len((tmp_path / "trace.jsonl").read_text().splitlines()) == 2


def test_load_missing_is_empty(tmp_path):
    assert load_trace(tmp_path) == []


def test_llm_call_emits_trace_with_cost(tmp_path):
    tr = Tracer(tmp_path)
    hook = tr.llm_hook(4)
    hook("t1", Completion(text="x", input_tokens=10, output_tokens=5, cost_usd=0.5), False)
    hook("t2", Completion(text="x", input_tokens=10, output_tokens=5, cost_usd=0.0), True)
    with tr.active():
        emit_tool_call(4, {"kind": "search", "query": "q"})
    tr.record(4, "in", "out", [], 0.0)
    [t] = load_trace(tmp_path)
    assert t.cost_usd == 0.5
    assert [c["kind"] for c in t.tool_calls] == ["llm", "llm", "search"]
    assert t.tool_calls[0]["tag"] == "t1" and t.tool_calls[1]["cached"] is True
