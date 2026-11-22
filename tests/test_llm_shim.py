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
    def __init__(self):
        self.calls = []

    def __call__(self, spec, system, user, seed):
        self.calls.append((system, user, seed))
        return "answer", 11, 7


@pytest.fixture
def shim_factory():
    made = []

    def make(tracker=None):
        t = Rec()
        s = LLMShim(LLM(SPEC, tracker=tracker or tr(), transport=t, sleep=lambda x: None), {MODEL}, "127.0.0.1", 0)
        s.start()
        made.append(s)
        return s, t
    yield make
    for s in made:
        s.stop()


def post(url, body, headers=None):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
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
