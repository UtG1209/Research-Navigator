"""Host-side OpenAI-compatible endpoint for ARC (D16, D27). ARC holds no keys: this process holds them
(through LLM's transport), enforces the model allowlist, and applies our cache, spend caps and rate limiter.
The caller's Authorization header is never read. Request logging is off so nothing sensitive is echoed."""
import json
import logging
import math
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from navigator.llm import LLM, OLLAMA_ERRORS, PARAMS, BudgetExceeded, ContextOverflow
from navigator.ratelimit import WaitTooLong
from navigator.schemas import GapList, schema_for, strip_marker

MAX_BODY = 20 * 1024 * 1024
UNSUPPORTED = ("tools", "tool_choice", "functions")
KNOWN = PARAMS | {"model", "messages", "seed", "stream", "n", *UNSUPPORTED}
log = logging.getLogger(__name__)


class LLMShim:
    def __init__(self, llm: LLM, allowed_models: set[str], host: str, port: int, max_wait_s: float | None = None):
        """max_wait_s: a rate-limit wait longer than this returns 503 + Retry-After instead of blocking (ARC's
        own timeout is 600 s). The runner watches budget_hit and retry_after to stop or pause the run."""
        self.llm, self.allowed, self.max_wait_s = llm, frozenset(allowed_models), max_wait_s
        self.budget_hit = threading.Event()
        self.n_ok = 0  # completed chat calls served; the runner uses it to prove ARC really had a model (E-L3)
        self.retry_after: float | None = None
        self.context_error: str | None = None  # a prompt did not fit the local model's context (D88)
        self.upstream_error: str | None = None  # class name of an Ollama failure; the runner fails the stage (D89)
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None
        self._ignored: set[str] = set()  # unknown request fields already logged

    @property
    def url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def _chat(self, req: dict) -> tuple[int, dict]:
        model = req.get("model")
        if not isinstance(model, str):
            return 400, _err("model must be a string", "invalid_request")
        if model not in self.allowed:
            return 403, _err(f"model {model!r} not allowed", "model_not_allowed")
        if req.get("stream"):
            return 400, _err("streaming not supported", "invalid_request")
        if used := [k for k in UNSUPPORTED if req.get(k)]:
            return 400, _err(f"{', '.join(used)} not supported by this endpoint", "invalid_request")
        if req.get("n", 1) != 1:
            return 400, _err("n != 1 not supported", "invalid_request")
        if new := set(req) - KNOWN - self._ignored:
            self._ignored |= new
            log.debug("ignoring request fields: %s", sorted(new))
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(
                isinstance(m, dict) and isinstance(m.get("content"), str) and isinstance(m.get("role"), str)
                for m in msgs):
            return 400, _err("messages must be a non-empty list of {role, content: str}", "invalid_request")
        msgs, marked = _strip_markers(msgs)
        system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        rest = [m for m in msgs if m["role"] != "system"]
        # one user turn passes through as is; a multi-turn history is flattened into a labelled transcript
        user = rest[0]["content"] if len(rest) == 1 else "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in rest)
        seed = req.get("seed") if isinstance(req.get("seed"), int) else None
        params = {k: req[k] for k in PARAMS if req.get(k) is not None}
        if marked and self.llm.spec.provider == "ollama":  # frozen stage-8 prompt asks for the gap list (D87)
            params["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "gap_list", "schema": schema_for(GapList)}}
        try:
            # no cache: an ARC retry of the same prompt must get a fresh sample (stage resume guards spend, D29)
            c = self.llm.complete(system, user, tag="arc", seed=seed, params=params, use_cache=False,
                                  max_wait=self.max_wait_s)
        except BudgetExceeded as e:
            self.budget_hit.set()
            return 429, _err(str(e), "budget_exceeded")
        except WaitTooLong as e:
            self.retry_after = e.wait_s
            return 503, _err(str(e), "rate_limit_wait"), {"Retry-After": str(math.ceil(e.wait_s))}
        except ContextOverflow as e:  # our own message (model, num_ctx, counts), no provider text
            self.context_error = str(e)
            log.warning("%s", e)
            return 400, _err(str(e), "context_length_exceeded")
        except OLLAMA_ERRORS as e:  # an operator fix, not a bug: one line, no traceback; the class name only upward
            self.upstream_error = type(e).__name__
            log.warning("upstream LLM call failed: %s", e)
            return 502, _err("upstream provider error", "upstream_error")
        except Exception:  # provider text stays host-side
            log.warning("upstream LLM call failed", exc_info=True)
            return 502, _err("upstream provider error", "upstream_error")
        self.n_ok += 1  # unlocked: a lost update can only undercount, never reach 0 after a call, so ==0 stays exact
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": c.text}, "finish_reason": c.finish_reason}],
            "usage": {"prompt_tokens": c.input_tokens, "completion_tokens": c.output_tokens,
                      "total_tokens": c.input_tokens + c.output_tokens},
        }

    def _handler(self):
        shim = self

        class H(BaseHTTPRequestHandler):
            timeout = 120  # a short body under a long Content-Length cannot pin a thread forever

            def _send(self, code: int, obj: dict, headers: dict | None = None):
                body = json.dumps(obj).encode()
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.split("?")[0] != "/v1/models":
                    return self._send(404, _err("not found", "not_found"))
                self._send(200, {"object": "list", "data": [
                    {"id": m, "object": "model", "owned_by": "navigator"} for m in sorted(shim.allowed)]})

            def do_POST(self):
                if self.path.split("?")[0] != "/v1/chat/completions":
                    return self._send(404, _err("not found", "not_found"))
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    if not 0 < n <= MAX_BODY:
                        raise ValueError("bad length")
                    req = json.loads(self.rfile.read(n))
                    if not isinstance(req, dict):
                        raise ValueError("not an object")
                except (ValueError, RecursionError):
                    return self._send(400, _err("body must be a JSON object", "invalid_request"))
                try:
                    out = shim._chat(req)
                except Exception:  # traceback to the host log only, never to the caller
                    log.error("shim request failed", exc_info=True)
                    out = 500, _err("internal shim error", "internal_error")
                self._send(*out)

            def log_message(self, fmt, *a):  # silent: never echo request data
                pass

        return H


def _strip_markers(msgs: list[dict]) -> tuple[list[dict], bool]:
    out, marked = [], False
    for m in msgs:
        text, found = strip_marker(m["content"])
        out.append({**m, "content": text})
        marked |= found
    return out, marked


def _err(msg: str, kind: str) -> dict:
    return {"error": {"message": msg, "type": kind}}
