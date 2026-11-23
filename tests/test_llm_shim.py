import json
import urllib.error
import urllib.request

import pytest

from navigator.config.loader import ModelSpec
from navigator.llm import LLM
from navigator.llm_shim import LLMShim
from tests.test_llm import tr

MODEL = "openai/gpt-oss-120b"
SPEC = ModelSpec(provider="groq", model=MODEL, training_cutoff="2024-06-01",
                 input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)
SECRET = "sk-caller-must-not-leak"


class Rec:
    def __init__(self, finish="stop", error=None):
        self.calls, self.params, self.finish, self.error = [], [], finish, error

    def __call__(self, spec, system, user, seed, params):
        self.calls.append((system, user, seed))
        self.params.append(params)
        if self.error:
            raise self.error
        return "answer", 11, 7, self.finish


@pytest.fixture
def shim_factory():
    made = []

    def make(tracker=None, **kw):
        t = Rec(**kw)
        s = LLMShim(LLM(SPEC, tracker=tracker or tr(), transport=t, sleep=lambda x: None), {MODEL}, "127.0.0.1", 0)
        s.start()
        made.append(s)
        return s, t
    yield make
    for s in made:
        s.stop()


def post(url, body, headers=None):
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def body(model=MODEL, **kw):
    return {"model": model, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}], **kw}


def test_shim_rejects_disallowed_model_403(shim_factory):
    s, t = shim_factory()
    code, out = post(s.url, body("gpt-5-post-T"))
    assert code == 403 and "not allowed" in out["error"]["message"]
    assert t.calls == []


def test_shim_ignores_caller_authorization_header(shim_factory, capsys, caplog):
    s, t = shim_factory()
    code, out = post(s.url, body(), {"Authorization": f"Bearer {SECRET}"})
    assert code == 200 and len(t.calls) == 1
    assert SECRET not in json.dumps(out)
    logs = capsys.readouterr()
    assert SECRET not in logs.out + logs.err + caplog.text


def test_shim_returns_openai_shape_with_usage(shim_factory):
    s, _ = shim_factory()
    code, out = post(s.url, body())
    assert code == 200 and out["object"] == "chat.completion" and out["model"] == MODEL
    assert out["choices"][0]["message"] == {"role": "assistant", "content": "answer"}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}


def test_shim_budget_exceeded_maps_to_429(shim_factory):
    s, t = shim_factory(tr(total=0.0))
    code, out = post(s.url, body())
    assert code == 429 and out["error"]["type"] == "budget_exceeded" and "cap hit" in out["error"]["message"]
    assert t.calls == []


def test_shim_models_endpoint_lists_only_allowed(shim_factory):
    s, _ = shim_factory()
    with urllib.request.urlopen(s.url + "/v1/models", timeout=10) as r:
        out = json.loads(r.read())
    assert [m["id"] for m in out["data"]] == [MODEL]


def test_shim_system_and_user_messages_mapped(shim_factory):
    s, t = shim_factory()
    msgs = [{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"},
            {"role": "user", "content": "U1"}]
    assert post(s.url, {"model": MODEL, "messages": msgs, "seed": 4})[0] == 200
    assert t.calls == [("S1\n\nS2", "U1", 4)]


def test_shim_rejects_streaming_and_bad_body(shim_factory):
    s, t = shim_factory()
    assert post(s.url, body(stream=True))[0] == 400
    assert post(s.url, {"model": MODEL, "messages": [{"role": "user", "content": [{"type": "text"}]}]})[0] == 400
    assert t.calls == []


def test_shim_non_string_model_returns_400(shim_factory):
    s, t = shim_factory()
    for bad in (["m"], {"a": 1}):
        code, out = post(s.url, body(bad))
        assert code == 400 and "model" in out["error"]["message"]
    assert t.calls == []


def test_shim_unhandled_error_returns_generic_500_without_details(shim_factory, monkeypatch, capsys):
    s, _ = shim_factory()
    def boom(req):
        raise RuntimeError("internal-detail-xyz")
    monkeypatch.setattr(s, "_chat", boom)
    code, out = post(s.url, body())
    raw = json.dumps(out)
    assert code == 500 and "internal-detail-xyz" not in raw and "Traceback" not in raw
    assert "Traceback" not in capsys.readouterr().err  # logged via logging, not printed by socketserver


def test_shim_deeply_nested_json_does_not_crash(shim_factory):
    s, t = shim_factory()
    code, out = post(s.url, b"[" * 200000 + b"]" * 200000)
    assert code in (400, 500) and "error" in out
    assert post(s.url, body())[0] == 200  # server still serving
    assert len(t.calls) == 1


def test_shim_forwards_max_tokens_temperature_stop(shim_factory):
    s, t = shim_factory()
    assert post(s.url, body(max_tokens=50, temperature=0.2, stop=["END"], top_p=0.9))[0] == 200
    assert t.params == [{"max_tokens": 50, "temperature": 0.2, "stop": ["END"]}]


def test_shim_forwards_response_format_json_object(shim_factory):
    s, t = shim_factory()
    assert post(s.url, body(response_format={"type": "json_object"}))[0] == 200
    assert t.params == [{"response_format": {"type": "json_object"}}]


def test_shim_returns_real_finish_reason_length(shim_factory):
    s, _ = shim_factory(finish="length")
    code, out = post(s.url, body())
    assert code == 200 and out["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize("extra", [{"tools": [{"type": "function"}]}, {"tool_choice": "auto"},
                                   {"functions": [{"name": "f"}]}])
def test_shim_rejects_tools_400(shim_factory, extra):
    s, t = shim_factory()
    code, out = post(s.url, body(**extra))
    assert code == 400 and "not supported" in out["error"]["message"]
    assert t.calls == []


def test_shim_rejects_n_greater_than_1_400(shim_factory):
    s, t = shim_factory()
    assert post(s.url, body(n=2))[0] == 400
    assert post(s.url, body(n=1))[0] == 200
    assert len(t.calls) == 1


def test_shim_502_body_has_no_provider_text(shim_factory):
    s, _ = shim_factory(error=RuntimeError("provider-said gsk-abc123"))
    code, out = post(s.url, body())
    assert code == 502 and "gsk-abc123" not in json.dumps(out) and "provider-said" not in json.dumps(out)


def test_shim_does_not_use_cache(shim_factory):
    s, t = shim_factory()
    post(s.url, body())
    post(s.url, body())
    assert len(t.calls) == 2


def test_shim_sets_budget_flag_on_budget_exceeded(shim_factory):
    s, _ = shim_factory(tr(total=0.0))
    assert not s.budget_hit.is_set()
    post(s.url, body())
    assert s.budget_hit.is_set()


def test_shim_returns_503_retry_after_when_wait_exceeds_max():
    from navigator.ratelimit import RateLimiter
    from tests.test_ratelimit import Clock
    c = Clock()
    limiter = RateLimiter(None, 100, None, now=c.now, sleep=c.sleep)
    limiter.acquire(100)
    limiter.record(100)
    t = Rec()
    s = LLMShim(LLM(SPEC, tracker=tr(), transport=t, limiter=limiter), {MODEL}, "127.0.0.1", 0, max_wait_s=300)
    s.start()
    try:
        req = urllib.request.Request(s.url + "/v1/chat/completions", data=json.dumps(body()).encode(),
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=10)
        assert e.value.code == 503 and e.value.headers["Retry-After"] == "86400"
        assert json.loads(e.value.read())["error"]["type"] == "rate_limit_wait"
        assert s.retry_after == pytest.approx(86400.0) and t.calls == [] and c.sleeps == []
    finally:
        s.stop()


# ---- Task 22: the gap-list schema marker

@pytest.fixture
def marker_shim():
    made = []

    def make(provider):
        spec = (ModelSpec(provider="ollama", model=MODEL, training_cutoff=None, training_cutoff_documented=False)
                if provider == "ollama" else SPEC)
        t = Rec()
        s = LLMShim(LLM(spec, tracker=tr(), transport=t, sleep=lambda x: None), {MODEL}, "127.0.0.1", 0)
        s.start()
        made.append(s)
        return s, t
    yield make
    for s in made:
        s.stop()


def _marked(where, **kw):
    from navigator.schemas import MARKER
    sys_ = f"S\n{MARKER}" if where == "system" else "S"
    user = f"{MARKER}\nU" if where == "user" else "U"
    return {"model": MODEL, "messages": [{"role": "system", "content": sys_}, {"role": "user", "content": user}], **kw}


@pytest.mark.parametrize("where", ["system", "user"])
def test_marker_attaches_gap_list_schema_for_ollama_and_is_removed(marker_shim, where):
    from navigator.schemas import GapList, schema_for
    s, t = marker_shim("ollama")
    assert post(s.url, _marked(where, response_format={"type": "json_object"}, temperature=0.3))[0] == 200
    assert t.calls == [("S", "U", None)]  # the model never sees the marker line
    assert t.params == [{"temperature": 0.3, "response_format": {
        "type": "json_schema", "json_schema": {"name": "gap_list", "schema": schema_for(GapList)}}}]


@pytest.mark.parametrize("where", ["system", "user"])
def test_marker_only_stripped_for_other_providers(marker_shim, where):
    s, t = marker_shim("groq")
    assert post(s.url, _marked(where, response_format={"type": "json_object"}))[0] == 200
    assert t.calls == [("S", "U", None)] and t.params == [{"response_format": {"type": "json_object"}}]


def test_no_marker_no_schema_for_ollama(marker_shim):
    s, t = marker_shim("ollama")
    assert post(s.url, body(response_format={"type": "json_object"}))[0] == 200
    assert t.params == [{"response_format": {"type": "json_object"}}] and t.calls == [("S", "U", None)]
