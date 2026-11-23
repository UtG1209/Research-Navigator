"""Ollama provider (Task 22): every test talks to a stdlib fake of Ollama's native /api/chat, never a real Ollama."""
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import yaml
from pydantic import ValidationError

from navigator.config.loader import ModelSpec, OllamaConfig, load_config, scientific_config_hash
from navigator.llm import (LLM, EmptyCompletion, OllamaModelMissing, OllamaTransport, OllamaUnavailable)
from navigator.llm_shim import LLMShim
from tests.test_config import BASE, _cfg
from tests.test_llm import tr

SPEC = ModelSpec(provider="ollama", model="qwen3:8b", training_cutoff=None, training_cutoff_documented=False)


class FakeOllama:
    """Replies with self.replies (status, body) in order, the last one repeating; records every request body."""

    def __init__(self, replies=None, delay=0.0):
        self.replies = replies or [(200, ok())]
        self.bodies, self.paths, self.delay = [], [], delay
        self.inflight = self.max_inflight = 0
        self._m = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                with fake._m:
                    fake.inflight += 1
                    fake.max_inflight = max(fake.max_inflight, fake.inflight)
                    fake.paths.append(self.path)
                    fake.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                    code, obj = fake.replies[min(len(fake.bodies), len(fake.replies)) - 1]
                time.sleep(fake.delay)
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                with fake._m:
                    fake.inflight -= 1

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def ok(content='{"gaps": []}', done_reason="stop", p=120, e=30):
    return {"model": "qwen3:8b", "message": {"role": "assistant", "content": content}, "done": True,
            "done_reason": done_reason, "prompt_eval_count": p, "eval_count": e}


@pytest.fixture
def fake():
    made = []

    def make(*a, **kw):
        f = FakeOllama(*a, **kw)
        made.append(f)
        return f
    yield make
    for f in made:
        f.stop()


def llm_for(f, **cfg):
    return LLM(SPEC, tracker=tr(), transport=OllamaTransport(OllamaConfig(base_url=f.url, **cfg)),
               sleep=lambda s: None)


# ---- request body

def test_request_body_is_native_chat_with_think_false_and_options(fake):
    f = fake()
    llm_for(f, num_ctx=8192).complete("SYS", "USR", tag="t", seed=7,
                                      params={"temperature": 0.7, "max_tokens": 300, "stop": "END"})
    assert f.paths == ["/api/chat"]
    b = f.bodies[0]
    assert b["model"] == "qwen3:8b" and b["stream"] is False and b["think"] is False
    assert b["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USR"}]
    assert b["options"] == {"num_ctx": 8192, "temperature": 0.7, "num_predict": 300, "stop": ["END"], "seed": 7}
    assert "format" not in b


def test_options_omit_what_the_caller_did_not_pass(fake):
    f = fake()
    llm_for(f).complete("s", "u", tag="t")
    # num_predict is the 1024-token reply allowance the pre-check reserved (review M1)
    assert f.bodies[0]["options"] == {"num_ctx": 16384, "num_predict": 1024} and "format" not in f.bodies[0]


def test_json_object_maps_to_format_json(fake):
    f = fake()
    llm_for(f).complete("s", "u", tag="t", params={"response_format": {"type": "json_object"}})
    assert f.bodies[0]["format"] == "json"


def test_json_schema_maps_to_format_schema(fake):
    f = fake()
    schema = {"type": "object", "properties": {"gaps": {"type": "array"}}, "required": ["gaps"]}
    llm_for(f).complete("s", "u", tag="t", params={"response_format": {
        "type": "json_schema", "json_schema": {"name": "gap_list", "schema": schema}}})
    assert f.bodies[0]["format"] == schema


def test_stop_list_passes_as_list(fake):
    f = fake()
    llm_for(f).complete("s", "u", tag="t", params={"stop": ["a", "b"]})
    assert f.bodies[0]["options"]["stop"] == ["a", "b"]


# ---- response mapping

def test_response_maps_text_tokens_and_zero_cost(fake):
    f = fake([(200, ok("hello", p=4800, e=250))])
    c = llm_for(f).complete("s", "u", tag="t")
    assert (c.text, c.input_tokens, c.output_tokens, c.cost_usd, c.finish_reason) == ("hello", 4800, 250, 0.0, "stop")


@pytest.mark.parametrize("done,want", [("stop", "stop"), ("length", "length"), ("load", "stop"), (None, "stop")])
def test_finish_reason_mapping(fake, done, want, caplog):
    f = fake([(200, ok("x", done_reason=done))])
    with caplog.at_level(logging.DEBUG, logger="navigator.llm"):
        assert llm_for(f).complete("s", "u", tag="t").finish_reason == want
    if done not in ("stop", "length"):
        assert "done_reason" in caplog.text


# ---- errors

def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_connection_refused_raises_ollama_unavailable_with_instructions():
    t = OllamaTransport(OllamaConfig(base_url=f"http://127.0.0.1:{_free_port()}"))
    with pytest.raises(OllamaUnavailable, match="ollama serve") as ei:
        LLM(SPEC, tracker=tr(), transport=t, sleep=lambda s: None).complete("s", "u", tag="t")
    assert "ollama pull qwen3:8b" in str(ei.value)
    assert ei.value.__cause__ is None and ei.value.__suppress_context__  # no chained traceback spam


def test_timeout_raises_ollama_unavailable(fake):
    f = fake(delay=1.0)
    with pytest.raises(OllamaUnavailable, match="ollama serve"):
        llm_for(f, timeout_s=0.2).complete("s", "u", tag="t")


def test_404_raises_model_missing_naming_the_model(fake):
    f = fake([(404, {"error": "model 'qwen3:8b' not found"})])
    with pytest.raises(OllamaModelMissing, match="qwen3:8b"):
        llm_for(f).complete("s", "u", tag="t")
    assert len(f.bodies) == 1  # not retried


def test_5xx_retried_then_success(fake):
    f = fake([(500, {"error": "boom"}), (503, {"error": "busy"}), (200, ok("fine"))])
    sleeps = []
    llm = LLM(SPEC, tracker=tr(), transport=OllamaTransport(OllamaConfig(base_url=f.url)), sleep=sleeps.append)
    assert llm.complete("s", "u", tag="t").text == "fine"
    assert len(f.bodies) == 3 and sleeps == [1, 2]


def test_5xx_gives_up_after_max_retries(fake):
    f = fake([(500, {"error": "boom"})])
    llm = LLM(SPEC, tracker=tr(), transport=OllamaTransport(OllamaConfig(base_url=f.url)), sleep=lambda s: None,
              max_retries=2)
    with pytest.raises(RuntimeError, match="500"):
        llm.complete("s", "u", tag="t")
    assert len(f.bodies) == 3


@pytest.mark.parametrize("content", ["", "   \n"])
def test_empty_content_raises_never_returns_empty_success(fake, content):
    f = fake([(200, ok(content))])
    with pytest.raises(EmptyCompletion):
        llm_for(f).complete("s", "u", tag="t")


def test_requests_are_serialised_one_in_flight(fake):
    f = fake(delay=0.3)
    a, b = llm_for(f), llm_for(f)  # separate LLMs and transports still share the one lock
    ts = [threading.Thread(target=x.complete, args=("s", "u"), kwargs={"tag": "t", "use_cache": False}) for x in (a, b)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(f.bodies) == 2 and f.max_inflight == 1


# ---- config

def _ollama_agent(**over):
    return {"provider": "ollama", "model": "qwen3:8b", "training_cutoff": None, "training_cutoff_documented": False,
            "input_usd_per_mtok": 0.0, "output_usd_per_mtok": 0.0, "tpm": None, "tpd": None, "rpm": None, **over}


def test_base_yaml_has_ollama_section_and_keeps_groq_agent():
    c = load_config(BASE)
    assert c.agent.provider == "groq"
    assert (c.ollama.base_url, c.ollama.num_ctx, c.ollama.timeout_s, c.ollama.think) == (
        "http://127.0.0.1:11434", 16384, 900, False)
    assert "provider: ollama" in BASE.read_text() and "qwen3:8b" in BASE.read_text()


def test_ollama_defaults():
    o = OllamaConfig()
    assert (o.base_url, o.num_ctx, o.timeout_s, o.think) == ("http://127.0.0.1:11434", 16384, 900, False)


def test_think_true_refused(tmp_path):
    with pytest.raises(ValidationError, match="think"):
        load_config(_cfg(tmp_path, ollama={"think": True}))


@pytest.mark.parametrize("n", [2047, 65537, 0])
def test_num_ctx_out_of_bounds_refused(n):
    with pytest.raises(ValidationError, match="num_ctx"):
        OllamaConfig(num_ctx=n)


@pytest.mark.parametrize("n", [2048, 65536])
def test_num_ctx_bounds_accepted(n):
    assert OllamaConfig(num_ctx=n).num_ctx == n


def test_ollama_agent_with_undocumented_cutoff_loads_with_loud_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        c = load_config(_cfg(tmp_path, agent=_ollama_agent()))
    assert c.agent.provider == "ollama" and c.agent.training_cutoff is None
    assert "UNDOCUMENTED" in caplog.text and "leak quiz" in caplog.text


def test_missing_cutoff_refused_unless_marked_undocumented(tmp_path):
    with pytest.raises(ValidationError, match="training_cutoff_documented"):
        load_config(_cfg(tmp_path, agent=_ollama_agent(training_cutoff_documented=True)))


def test_undocumented_flag_with_a_date_refused(tmp_path):
    with pytest.raises(ValidationError, match="training_cutoff_documented"):
        load_config(_cfg(tmp_path, agent=_ollama_agent(training_cutoff="2024-01-01")))


def test_leak_quiz_guard_cannot_be_switched_off(tmp_path):
    # the undocumented-cutoff path relies on the quiz guard: Config.guards is not optional, so it is always configured
    with pytest.raises(ValidationError, match="guards"):
        load_config(_cfg(tmp_path, agent=_ollama_agent(), guards=None))


def test_ollama_documented_cutoff_still_needs_3_months(tmp_path):
    with pytest.raises(ValidationError, match="3 months"):
        load_config(_cfg(tmp_path, agent=_ollama_agent(training_cutoff="2025-06-01", training_cutoff_documented=True)))


def test_ollama_judge_still_must_differ(tmp_path):
    with pytest.raises(ValidationError, match="different providers"):
        load_config(_cfg(tmp_path, agent=_ollama_agent(),
                         judge=_ollama_agent(model="other", training_cutoff="2024-01-01",
                                             training_cutoff_documented=True)))


@pytest.mark.parametrize("over", [{"tpm": 8000}, {"rpm": 30}, {"input_usd_per_mtok": 0.1}])
def test_ollama_spec_refuses_rate_limits_and_prices(over):
    with pytest.raises(ValidationError, match="local"):
        ModelSpec(**_ollama_agent(**over))


def test_ollama_base_url_and_timeout_are_operational_but_num_ctx_is_not():
    d = yaml.safe_load(BASE.read_text())
    h = scientific_config_hash(yaml.safe_dump(d))
    d["ollama"].update(base_url="http://10.0.0.2:11434", timeout_s=60)
    assert scientific_config_hash(yaml.safe_dump(d)) == h
    d["ollama"]["num_ctx"] = 8192
    assert scientific_config_hash(yaml.safe_dump(d)) != h


def test_factory_uses_ollama_transport_with_config(monkeypatch, tmp_path):
    from navigator.systems import factory
    monkeypatch.setattr(factory, "_agent", None)
    cfg = load_config(_cfg(tmp_path, agent=_ollama_agent(), ollama={"base_url": "http://127.0.0.1:1", "num_ctx": 4096}))
    a = factory.get_agent(cfg)
    assert isinstance(a.llm.transport, OllamaTransport) and a.llm.transport.cfg.num_ctx == 4096
    assert a.limiter is None
    monkeypatch.setattr(factory, "_agent", None)


# ---- shim against the fake Ollama

def _post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def shim_on(fake):
    made = []

    def make(f):
        s = LLMShim(llm_for(f), {"qwen3:8b"}, "127.0.0.1", 0)
        s.start()
        made.append(s)
        return s
    yield make
    for s in made:
        s.stop()


def _req(**kw):
    return {"model": "qwen3:8b", "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
            **kw}


def test_shim_maps_openai_fields_to_ollama(fake, shim_on):
    f = fake([(200, ok("answer", p=11, e=7))])
    code, out = _post(shim_on(f).url, _req(response_format={"type": "json_object"}, max_tokens=99,
                                           temperature=0.2, stop=["X"]))
    assert code == 200 and out["choices"][0]["message"]["content"] == "answer"
    assert out["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    b = f.bodies[0]
    assert b["format"] == "json" and b["think"] is False
    assert b["options"] == {"num_ctx": 16384, "num_predict": 99, "temperature": 0.2, "stop": ["X"]}


def test_shim_json_schema_maps_to_format(fake, shim_on):
    f = fake()
    schema = {"type": "object"}
    _post(shim_on(f).url, _req(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}))
    assert f.bodies[0]["format"] == schema


def test_shim_keeps_rejections_for_ollama(fake, shim_on):
    f = fake()
    s = shim_on(f)
    assert _post(s.url, _req(model="llama3:70b"))[0] == 403
    assert _post(s.url, _req(stream=True))[0] == 400
    assert _post(s.url, _req(tools=[{"type": "function"}]))[0] == 400
    assert _post(s.url, _req(n=2))[0] == 400
    assert f.bodies == []


def test_shim_ollama_down_is_502_without_traceback(shim_on, caplog):
    f = FakeOllama()
    f.stop()  # nothing listens on that port any more
    s = shim_on(f)
    with caplog.at_level(logging.WARNING):
        code, out = _post(s.url, _req())
    assert code == 502 and out["error"]["type"] == "upstream_error"
    assert "ollama serve" in caplog.text and "Traceback" not in caplog.text


# ---- leak guard data check with an undocumented cutoff

def test_guard_data_check_uses_T_minus_3_months_when_cutoff_undocumented(tmp_path):
    from datetime import date

    from navigator.guards import LeakDetected, run_all_guards
    from tests.test_guards import FakeLLM, FakeSearch, ctrl, item, kp
    cfg = load_config(_cfg(tmp_path, agent=_ollama_agent()))
    args = dict(search_control=ctrl(), min_pre_correct=1)
    ok_ = run_all_guards(FakeSearch(control=ctrl()), FakeLLM({"p": "ans"}), [kp()], [item("q", ["ans"])],
                         [item("p", ["ans"], d=date(2025, 4, 30))], cfg, **args)
    assert ok_[0].passed
    with pytest.raises(LeakDetected, match="training cutoff"):
        run_all_guards(FakeSearch(control=ctrl()), FakeLLM({"p": "ans"}), [kp()], [item("q", ["ans"])],
                       [item("p", ["ans"], d=date(2025, 5, 1))], cfg, **args)


# ---- fix wave: context truncation fails closed (D88)

from navigator.llm import PromptTooLong, PromptTruncated, estimate_tokens  # noqa: E402


def test_estimate_overflow_raises_before_any_request(fake):
    f = fake()
    llm = llm_for(f, num_ctx=2048)
    with pytest.raises(PromptTooLong, match="num_ctx") as ei:
        llm.complete("s", "x" * 3 * 1100, tag="t")  # ~1101 tokens + 1024 default reply > 2048
    assert f.bodies == [] and "qwen3:8b" in str(ei.value) and "2048" in str(ei.value)
    with pytest.raises(PromptTooLong):
        llm.complete("s", "x" * 3 * 500, tag="t", params={"max_tokens": 1600})  # num_predict counts too
    assert f.bodies == []


def test_prompt_just_below_limit_succeeds(fake):
    f = fake()
    # estimate = ceil(len("s" + "\n" + user) / 3) = 3072 / 3 = 1024; plus the 1024 default reply == 2048: fits
    assert llm_for(f, num_ctx=2048).complete("s", "x" * 3070, tag="t").text == '{"gaps": []}'
    assert len(f.bodies) == 1
    with pytest.raises(PromptTooLong):  # one character more is one estimated token over
        llm_for(f, num_ctx=2048).complete("s", "x" * 3073, tag="t")
    assert len(f.bodies) == 1


def test_estimator_is_a_conservative_chars_over_3():
    assert estimate_tokens("") == 0 and estimate_tokens("abc") == 1 and estimate_tokens("abcd") == 2


def test_estimator_injectable(fake):
    f = fake()
    seen = []

    def est(text):
        seen.append(text)
        return 99_999
    t = OllamaTransport(OllamaConfig(base_url=f.url), estimate=est)
    with pytest.raises(PromptTooLong):
        LLM(SPEC, tracker=tr(), transport=t, sleep=lambda s: None).complete("SYS", "USR", tag="t")
    assert seen and "SYS" in seen[0] and "USR" in seen[0] and f.bodies == []
    ok_t = OllamaTransport(OllamaConfig(base_url=f.url), estimate=lambda text: 1)
    assert LLM(SPEC, tracker=tr(), transport=ok_t, sleep=lambda s: None).complete("s", "u" * 90_000, tag="t").text


@pytest.mark.parametrize("p,e", [(16384, 0), (16100, 10), (15000, 1100), (16000, 300)])
def test_response_at_ceiling_raises_prompt_truncated(fake, p, e):
    f = fake([(200, ok("looks fine", p=p, e=e))])
    with pytest.raises(PromptTruncated, match="ollama.num_ctx") as ei:
        llm_for(f).complete("s", "u", tag="t")
    assert all(s in str(ei.value) for s in ("qwen3:8b", "16384", str(p)))


def test_response_below_ceiling_is_fine(fake):
    f = fake([(200, ok("fine", p=15000, e=1000))])  # 16000 < 98 percent of 16384 (16056.3)
    assert llm_for(f).complete("s", "u", tag="t").text == "fine"


def test_prompt_truncated_not_retried(fake):
    f = fake([(200, ok("x", p=16384, e=5))])
    sleeps = []
    llm = LLM(SPEC, tracker=tr(), transport=OllamaTransport(OllamaConfig(base_url=f.url)), sleep=sleeps.append)
    with pytest.raises(PromptTruncated):
        llm.complete("s", "u", tag="t")
    assert len(f.bodies) == 1 and sleeps == []


def test_context_errors_reach_on_call_as_a_failed_call(fake):
    f = fake([(200, ok("x", p=16384, e=5))])
    llm = llm_for(f)
    calls = []
    llm.on_call = lambda tag, comp, cached: calls.append((tag, comp.finish_reason, comp.text))
    with pytest.raises(PromptTruncated):
        llm.complete("s", "u", tag="t1")
    with pytest.raises(PromptTooLong):
        llm.complete("s", "x" * 100_000, tag="t2")
    assert calls == [("t1", "context_overflow", ""), ("t2", "context_overflow", "")]


def test_trace_marks_context_overflow_call_as_failed(tmp_path):
    from navigator.llm import Completion
    from navigator.loop.trace import Tracer, load_trace
    tr_ = Tracer(tmp_path)
    hook = tr_.llm_hook(5)
    hook("arc", Completion(text="", input_tokens=0, output_tokens=0, cost_usd=0.0,
                           finish_reason="context_overflow"), False)
    hook("arc", Completion(text="ok", input_tokens=1, output_tokens=1, cost_usd=0.0), False)
    tr_.record(5, {}, {}, [], 0.0)
    a, b = load_trace(tmp_path)[0].tool_calls
    assert a["failed"] == "context_overflow" and "failed" not in b


def test_shim_maps_prompt_errors_to_400_with_message(fake, shim_on, caplog):
    f = fake([(200, ok("x", p=16384, e=1))])
    s = shim_on(f)
    code, out = _post(s.url, _req())
    assert code == 400 and out["error"]["type"] == "context_length_exceeded"
    assert "ollama.num_ctx" in out["error"]["message"] and "qwen3:8b" in out["error"]["message"]
    assert s.context_error and "ollama.num_ctx" in s.context_error


def test_shim_rejects_oversized_arc_request_for_ollama(fake, shim_on):
    f = fake()
    s = shim_on(f)
    big = {"model": "qwen3:8b", "messages": [{"role": "system", "content": "S"},
                                             {"role": "user", "content": "paper abstract " * 5000}]}
    code, out = _post(s.url, big)
    assert code == 400 and out["error"]["type"] == "context_length_exceeded"
    assert "num_ctx" in out["error"]["message"] and f.bodies == []  # never forwarded to Ollama
    assert s.context_error is not None


# ---- Task 22 review wave

def test_num_predict_defaults_to_reserved_allowance(fake):
    from navigator.llm import REPLY_ALLOWANCE
    f = fake()
    llm_for(f).complete("s", "u", tag="t")
    llm_for(f).complete("s", "u", tag="t2", params={"max_tokens": 77})
    assert [b["options"]["num_predict"] for b in f.bodies] == [REPLY_ALLOWANCE, 77] and REPLY_ALLOWANCE == 1024


def test_lock_acquire_times_out_and_raises_ollama_busy(fake):
    from navigator.llm import _OLLAMA_LOCK, OllamaBusy
    f = fake()
    assert _OLLAMA_LOCK.acquire(timeout=5)  # an abandoned request still holds the one slot
    try:
        t0 = time.monotonic()
        with pytest.raises(OllamaBusy, match="timeout_s"):
            llm_for(f, timeout_s=0.3).complete("s", "u", tag="t")
        assert 0.25 <= time.monotonic() - t0 < 3 and f.bodies == []
    finally:
        _OLLAMA_LOCK.release()
    assert llm_for(f).complete("s", "u", tag="t").text  # the slot is free again


@pytest.mark.parametrize("provider", ["groq", "anthropic"])
def test_undocumented_cutoff_only_for_ollama(provider):
    with pytest.raises(ValidationError, match="ollama"):
        ModelSpec(provider=provider, model="m", training_cutoff=None, training_cutoff_documented=False)
    assert ModelSpec(provider=provider, model="m", training_cutoff="2024-01-01").training_cutoff_documented


ARC_TRANSIENT_400 = ("rate limit", "ratelimit", "overloaded", "temporarily", "capacity", "throttl", "too many",
                     "retry")  # vendor researchclaw/llm/client.py:378-392: a 400 body with one of these is retried


def test_context_error_message_avoids_arc_transient_keywords(fake, shim_on):
    f = fake([(200, ok("x", p=16384, e=1))])
    s = shim_on(f)
    bodies = []
    for req in (_req(), {"model": "qwen3:8b", "messages": [{"role": "user", "content": "w " * 40000}]}):
        rq = urllib.request.Request(s.url + "/v1/chat/completions", data=json.dumps(req).encode(),
                                    headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(rq, timeout=10)
        assert ei.value.code == 400
        bodies.append(ei.value.read().decode().lower())
    assert "truncated" in bodies[0] and "too long" in bodies[1]  # PromptTruncated, then PromptTooLong
    assert not [k for b in bodies for k in ARC_TRANSIENT_400 if k in b]


def test_completion_carries_prompt_estimate_and_trace_records_it(fake, tmp_path):
    from navigator.loop.trace import Tracer, context_summary
    f = fake([(200, ok("x", p=40, e=3))])
    llm = llm_for(f)
    tr_ = Tracer(tmp_path / "r1")
    llm.on_call = tr_.llm_hook(5)
    c = llm.complete("s", "u" * 299, tag="t")
    assert c.prompt_estimate == estimate_tokens("s\n" + "u" * 299) == 101
    tr_.record(5, {}, {}, [], 0.0)
    Tracer(tmp_path / "r2").record(6, {}, {}, [{"kind": "llm", "input_tokens": 9000, "prompt_est": 9500,
                                                "output_tokens": 1, "cost_usd": 0.0}], 0.0)
    out = context_summary(tmp_path)
    assert "stage 5: max estimated prompt 101, max actual prompt 40" in out
    assert "stage 6: max estimated prompt 9500, max actual prompt 9000" in out
    assert context_summary(tmp_path / "none") == ""


OLLAMA_ERRS = ["OllamaUnavailable", "OllamaModelMissing", "OllamaBusy", "PromptTooLong", "PromptTruncated",
               "EmptyCompletion"]


def _err(name):
    import navigator.llm as m
    return getattr(m, name)(f"{name} happened")


@pytest.mark.parametrize("name", OLLAMA_ERRS)
@pytest.mark.parametrize("cli", ["devbaseline", "experiment", "noise", "loop"])
def test_cli_maps_ollama_errors_to_exit_2(monkeypatch, capsys, tmp_path, cli, name):
    def boom(*a, **k):
        raise _err(name)
    if cli == "devbaseline":
        from navigator.devbaseline import cli as m
        monkeypatch.setattr(m, "_run", boom)
        argv = ["run-baseline", "--total-cap", "1"]
    elif cli == "experiment":
        from navigator import experiment_cli as m
        monkeypatch.setattr(m, "_make_deps", lambda *a: None)
        monkeypatch.setattr(m, "run_test_experiment", boom)
        argv = ["--confirm-live", "--total-cap", "1", "--runs-dir", str(tmp_path)]
    elif cli == "noise":
        from navigator import noise_cli as m
        monkeypatch.setattr(m, "_make_deps", lambda *a: None)
        monkeypatch.setattr(m, "run_noise", boom)
        argv = ["--total-cap", "1", "--runs-dir", str(tmp_path)]
    else:
        from navigator.loop import __main__ as m
        monkeypatch.setattr(m, "_start", boom)
        argv = ["--total-cap", "1", "--runs-dir", str(tmp_path)]
    assert m.main(argv) == 2
    err = capsys.readouterr().err
    assert f"{name} happened" in err and "Traceback" not in err


def test_shim_logs_empty_completion_without_traceback(caplog):
    from navigator.llm import EmptyCompletion

    def empty(*a):
        raise EmptyCompletion("Ollama returned empty content for qwen3:8b")
    s = LLMShim(LLM(SPEC, tracker=tr(), transport=empty, sleep=lambda x: None), {"qwen3:8b"}, "127.0.0.1", 0)
    s.start()
    try:
        with caplog.at_level(logging.WARNING):
            code, _ = _post(s.url, _req())
    finally:
        s.stop()
    assert code == 502 and s.upstream_error == "EmptyCompletion"
    assert "empty content" in caplog.text and "Traceback" not in caplog.text
