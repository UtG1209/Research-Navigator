"""Host-side OpenAI-compatible endpoint for ARC (D16, D27). ARC holds no keys: this process holds them
(through LLM's transport), enforces the model allowlist, and applies our cache, spend caps and rate limiter.
The caller's Authorization header is never read. Request logging is off so nothing sensitive is echoed."""
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from navigator.llm import LLM, BudgetExceeded

MAX_BODY = 20 * 1024 * 1024


class LLMShim:
    def __init__(self, llm: LLM, allowed_models: set[str], host: str, port: int):
        self.llm, self.allowed = llm, frozenset(allowed_models)
        self._server = ThreadingHTTPServer((host, port), self._handler())
        self._server.daemon_threads = True
        self._thread: threading.Thread | None = None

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
        if model not in self.allowed:
            return 403, _err(f"model {model!r} not allowed", "model_not_allowed")
        if req.get("stream"):
            return 400, _err("streaming not supported", "invalid_request")
        msgs = req.get("messages")
        if not isinstance(msgs, list) or not msgs or not all(
                isinstance(m, dict) and isinstance(m.get("content"), str) and isinstance(m.get("role"), str)
                for m in msgs):
            return 400, _err("messages must be a non-empty list of {role, content: str}", "invalid_request")
        system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        rest = [m for m in msgs if m["role"] != "system"]
        # one user turn passes through as is; a multi-turn history is flattened into a labelled transcript
        user = rest[0]["content"] if len(rest) == 1 else "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in rest)
        seed = req.get("seed") if isinstance(req.get("seed"), int) else None
        try:
            c = self.llm.complete(system, user, tag="arc", seed=seed)
        except BudgetExceeded as e:
            return 429, _err(str(e), "budget_exceeded")
        except Exception as e:  # message only: provider errors carry no key, and the traceback stays here
            return 502, _err(f"{type(e).__name__}: {e}", "upstream_error")
        return 200, {
            "id": f"chatcmpl-{uuid.uuid4().hex}", "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": c.text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": c.input_tokens, "completion_tokens": c.output_tokens,
                      "total_tokens": c.input_tokens + c.output_tokens},
        }

    def _handler(self):
        shim = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code: int, obj: dict):
                body = json.dumps(obj).encode()
                self.send_response(code)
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
                except ValueError:
                    return self._send(400, _err("body must be a JSON object", "invalid_request"))
                self._send(*shim._chat(req))

            def log_message(self, fmt, *a):  # silent: never echo request data
                pass

        return H


def _err(msg: str, kind: str) -> dict:
    return {"error": {"message": msg, "type": kind}}
