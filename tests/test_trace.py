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


def _seed(tmp_path):
    Tracer(tmp_path).record(1, "a", "b", [], 0.0)
    Tracer(tmp_path).record(2, "c", "d", [], 0.0)
    return tmp_path / "trace.jsonl"


def test_load_trace_skips_truncated_last_line(tmp_path):
    p = _seed(tmp_path)
    p.write_text(p.read_text() + '{"stage": 3, "inp')
    assert [t.stage for t in load_trace(tmp_path)] == [1, 2]


def test_load_trace_raises_on_corrupt_middle_line(tmp_path):
    import pytest
    p = _seed(tmp_path)
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], "{broken", lines[1]]) + "\n")
    with pytest.raises(ValueError):
        load_trace(tmp_path)


def test_load_trace_empty_file_returns_empty_list(tmp_path):
    (tmp_path / "trace.jsonl").write_text("")
    assert load_trace(tmp_path) == []


def test_tracer_reopen_truncates_dangling_fragment(tmp_path, caplog):
    p = _seed(tmp_path)
    good = p.read_text()
    p.write_text(good + '{"stage": 3, "inp')
    Tracer(tmp_path)
    assert p.read_text() == good
    assert "dangling" in caplog.text


def test_tracer_reopen_clean_file_untouched(tmp_path):
    p = _seed(tmp_path)
    before = p.read_bytes()
    Tracer(tmp_path)
    assert p.read_bytes() == before


def test_tracer_record_after_reopen_loads_cleanly(tmp_path):
    p = _seed(tmp_path)
    p.write_text(p.read_text() + '{"stage": 3, "inp')
    Tracer(tmp_path).record(3, "e", "f", [], 0.0)
    assert [t.stage for t in load_trace(tmp_path)] == [1, 2, 3]


def test_tracer_reopen_file_with_only_fragment(tmp_path):
    (tmp_path / "trace.jsonl").write_text('{"stage": 1')
    Tracer(tmp_path).record(1, "a", "b", [], 0.0)
    assert [t.stage for t in load_trace(tmp_path)] == [1]


def test_tracer_reopen_keeps_valid_final_record_without_newline(tmp_path):
    p = _seed(tmp_path)
    p.write_text(p.read_text().rstrip("\n"))  # complete last record, newline lost
    Tracer(tmp_path).record(3, "e", "f", [], 0.0)
    assert [t.stage for t in load_trace(tmp_path)] == [1, 2, 3]


def test_tracer_reopen_empty_file(tmp_path):
    p = tmp_path / "trace.jsonl"
    p.write_text("")
    Tracer(tmp_path)
    assert p.read_text() == ""
    Tracer(tmp_path).record(1, "a", "b", [], 0.0)
    assert [t.stage for t in load_trace(tmp_path)] == [1]


# ---------------- Task 21 Group D ----------------

def test_D3_non_serialisable_input_keeps_pending_calls(tmp_path):
    import pytest
    from pydantic_core import PydanticSerializationError
    t = Tracer(tmp_path)
    t.emit(4, {"kind": "search", "query": "q", "cost_usd": 0.0})
    with pytest.raises(PydanticSerializationError):
        t.record(4, {"bad": object()}, {}, [], 0.0)
    assert not (tmp_path / "trace.jsonl").exists() or (tmp_path / "trace.jsonl").read_text() == ""
    t.record(4, {"ok": 1}, {}, [], 0.0)
    assert load_trace(tmp_path)[0].tool_calls == [{"kind": "search", "query": "q", "cost_usd": 0.0}]


def test_D3_threads_emit_and_record_without_loss(tmp_path):
    import threading
    t = Tracer(tmp_path)

    def work(stage):
        for i in range(50):
            t.emit(stage, {"kind": "search", "i": i, "cost_usd": 0.0})
        t.record(stage, {}, {}, [], 0.0)
    th = [threading.Thread(target=work, args=(s,)) for s in range(8)]
    for x in th:
        x.start()
    for x in th:
        x.join()
    recs = load_trace(tmp_path)
    assert sorted(r.stage for r in recs) == list(range(8)) and all(len(r.tool_calls) == 50 for r in recs)
    assert hasattr(t, "_lock")


def test_D3_docstring_states_contextvar_does_not_propagate_to_threads():
    from navigator.loop import trace
    assert "does NOT propagate into thread pools" in trace.__doc__
