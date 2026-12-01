import hashlib
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from navigator.config.loader import Budgets, ModelSpec, OllamaConfig

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


class RateLimited(RuntimeError):
    """Raised by a transport on HTTP 429."""


class OllamaUnavailable(RuntimeError):
    """Ollama did not answer (connection refused or timed out)."""


class OllamaModelMissing(RuntimeError):
    """Ollama answered 404: the model is not pulled."""


class OllamaServerError(RuntimeError):
    """Ollama answered 5xx: retried like a rate limit."""


class OllamaBusy(RuntimeError):
    """The one Ollama slot stayed taken for timeout_s: an abandoned request may still hold it (D89)."""


class EmptyCompletion(RuntimeError):
    """The provider returned no text. Never passed on as a successful empty answer."""


class ContextOverflow(RuntimeError):
    """A prompt does not fit the local model's context. Never retried: the same prompt would overflow again."""


class PromptTooLong(ContextOverflow):
    """Refused before sending: the estimated prompt plus the reply allowance exceeds num_ctx."""


class PromptTruncated(ContextOverflow):
    """Ollama's counts reached num_ctx, so it presumably cut the prompt; the reply is not returned (D88)."""


def estimate_tokens(text: str) -> int:
    """Characters / 3.0, rounded up: an overestimate for English prose (about 4 characters per token)."""
    return -(-len(text) // 3)


REPLY_ALLOWANCE = 1024  # tokens reserved for the reply when the caller gives no max_tokens


def check_fits(model: str, num_ctx: int, text: str, max_tokens: int | None = None, *,
               estimate: Callable[[str], int] = estimate_tokens, hint: str = "ollama.num_ctx") -> None:
    """Raise PromptTooLong if estimate(text) plus the reply allowance exceeds num_ctx."""
    est, reply = estimate(text), max_tokens or REPLY_ALLOWANCE
    if est + reply > num_ctx:
        raise PromptTooLong(f"prompt too long for {model}: about {est} prompt tokens (estimated) plus {reply} for "
                            f"the reply exceed num_ctx {num_ctx}; Ollama would silently truncate it. "
                            f"Raise {hint} or shorten the inputs")


class Completion(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    finish_reason: str = "stop"  # OpenAI vocabulary: stop, length, ...
    prompt_estimate: int | None = None  # estimate_tokens(system + "\n" + user), for sizing num_ctx (D89)


PARAMS = frozenset({"max_tokens", "temperature", "stop", "response_format"})

# transport(spec, system, user, seed, params) -> (text, input_tokens, output_tokens, finish_reason)
Transport = Callable[[ModelSpec, str, str, int | None, dict], tuple[str, int, int, str]]

_ANTHROPIC_STOP = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


_OLLAMA_LOCK = threading.Lock()  # Ollama serves one request at a time on this machine: one in flight (D85)


class OllamaTransport:
    """Ollama's native POST {base_url}/api/chat, stream off, thinking off. Unverified live (Ollama not running)."""

    def __init__(self, cfg: OllamaConfig, estimate: Callable[[str], int] = estimate_tokens):
        self.cfg, self.estimate = cfg, estimate

    def __call__(self, spec: ModelSpec, system: str, user: str, seed: int | None, params: dict):
        # Ollama truncates an over-long prompt silently, so refuse before sending (D88)
        check_fits(spec.model, self.cfg.num_ctx, system + "\n" + user, params.get("max_tokens"),
                   estimate=self.estimate)
        options: dict = {"num_ctx": self.cfg.num_ctx}
        if "temperature" in params:
            options["temperature"] = params["temperature"]
        # bound the reply by what check_fits reserved, also when the caller gave no max_tokens (review M1)
        options["num_predict"] = params.get("max_tokens") or REPLY_ALLOWANCE
        if "stop" in params:
            options["stop"] = [params["stop"]] if isinstance(params["stop"], str) else list(params["stop"])
        if seed is not None:
            options["seed"] = seed  # noise repeats vary the seed (rule 7)
        body = {"model": spec.model, "stream": False, "think": False, "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        rf = params.get("response_format") or {}
        if rf.get("type") == "json_schema":
            body["format"] = rf["json_schema"]["schema"]
        elif rf.get("type") == "json_object":
            body["format"] = "json"
        req = urllib.request.Request(self.cfg.base_url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        down = (f"Ollama at {self.cfg.base_url} did not answer. Start it with `ollama serve` and make sure the model "
                f"is pulled with `ollama pull {spec.model}`")
        # shortcut: a caller that disconnected while waiting here is not noticed (the socket is the shim's, not
        # ours); the acquire timeout bounds the wait instead. Upgrade if abandoned requests show up in practice.
        if not _OLLAMA_LOCK.acquire(timeout=self.cfg.timeout_s):
            raise OllamaBusy(f"Ollama slot still busy after ollama.timeout_s {self.cfg.timeout_s} s for "
                             f"{spec.model}: another request holds it")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code == 404:
                raise OllamaModelMissing(f"Ollama has no model {spec.model!r}: run `ollama pull {spec.model}` "
                                         f"({detail})") from None
            if e.code >= 500:
                raise OllamaServerError(f"Ollama HTTP {e.code}: {detail}") from None
            raise RuntimeError(f"Ollama HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError) as e:
            raise OllamaUnavailable(f"{down} ({getattr(e, 'reason', e)})") from None
        finally:
            _OLLAMA_LOCK.release()
        text = (out.get("message") or {}).get("content") or ""
        if not text.strip():
            raise EmptyCompletion(f"Ollama returned empty content for {spec.model}")
        p, e = out.get("prompt_eval_count") or 0, out.get("eval_count") or 0
        if p + e >= 0.98 * self.cfg.num_ctx:  # counts are after truncation: at the ceiling, presume it happened
            raise PromptTruncated(f"Ollama context full for {spec.model}: prompt_eval_count {p} + eval_count {e} "
                                  f"is within 2 percent of num_ctx {self.cfg.num_ctx}, so the prompt was presumably "
                                  f"truncated. Raise ollama.num_ctx or shorten the inputs")
        done = out.get("done_reason")
        if done not in ("stop", "length"):
            log.debug("Ollama done_reason %r mapped to stop", done)
            done = "stop"
        return text, p, e, done


def default_transport(spec: ModelSpec, system: str, user: str, seed: int | None, params: dict):
    """Real provider call. Unverified live: no API keys were available when written."""
    if spec.provider == "ollama":  # base.yaml defaults; factory.get_agent passes OllamaTransport(cfg.ollama)
        return OllamaTransport(OllamaConfig())(spec, system, user, seed, params)
    if spec.provider == "groq":
        import groq

        try:
            r = groq.Groq().chat.completions.create(
                model=spec.model, seed=seed, **params,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        except groq.RateLimitError as e:
            raise RateLimited() from e
        ch = r.choices[0]
        return ch.message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens, ch.finish_reason or "stop"
    import anthropic

    # response_format has no Anthropic equivalent and is dropped; callers rely on the prompt for JSON.
    # SDK 2.x messages.create has no temperature, so judge determinism comes from the LLM cache, not sampling settings.
    extra = {}
    if "stop" in params:
        extra["stop_sequences"] = [params["stop"]] if isinstance(params["stop"], str) else list(params["stop"])
    try:
        r = anthropic.Anthropic().messages.create(
            model=spec.model, max_tokens=params.get("max_tokens", 8192), system=system,
            messages=[{"role": "user", "content": user}], thinking={"type": "disabled"}, **extra)  # E-L12
    except anthropic.RateLimitError as e:
        raise RateLimited() from e
    text = "".join(b.text for b in r.content if b.type == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens, _ANTHROPIC_STOP.get(r.stop_reason, r.stop_reason or "stop")


class SpendTracker:
    """Shared spend across LLM instances, with per_run / per_round / total caps."""

    def __init__(self, budgets: Budgets):
        self.budgets = budgets
        self.run = self.round = self.total = 0.0
        self._lock = threading.Lock()  # the shim serves parallel requests

    def check(self, tag: str) -> None:
        for scope in ("total", "round", "run"):  # widest first so equal caps name the widest
            spent, cap = getattr(self, scope), getattr(self.budgets, f"per_{scope}_usd" if scope != "total" else "total_usd")
            if spent >= cap:
                name = "total" if scope == "total" else f"per_{scope}"
                raise BudgetExceeded(f"{name} cap hit: spent {spent:.4f} of {cap} USD before call '{tag}'")

    def charge(self, usd: float) -> None:
        with self._lock:
            self.run += usd
            self.round += usd
            self.total += usd

    def new_run(self) -> None:
        self.run = 0.0

    def new_round(self) -> None:
        self.run = self.round = 0.0


class LLM:
    def __init__(self, spec: ModelSpec, *, tracker: SpendTracker, transport: Transport = default_transport,
                 cache_dir: Path | None = None, on_call: Callable[[str, Completion, bool], None] | None = None,
                 max_retries: int = 5, sleep: Callable[[float], None] = time.sleep, limiter=None):
        self.spec, self.tracker, self.transport, self.limiter = spec, tracker, transport, limiter
        self.cache_dir, self.on_call = cache_dir, on_call
        self.max_retries, self.sleep = max_retries, sleep
        self.spent = 0.0
        self._mem: dict[str, Completion] = {}

    def _key(self, system, user, seed, params=None) -> str:
        # no params keeps the pre-params key, so existing caches stay valid
        parts = [self.spec.provider, self.spec.model, system, user, seed] + ([params] if params else [])
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cached(self, key: str) -> Completion | None:
        if key in self._mem:
            return self._mem[key]
        if self.cache_dir and (p := self.cache_dir / f"{key}.json").exists():
            return Completion.model_validate_json(p.read_text())
        return None

    def complete(self, system: str, user: str, *, tag: str, use_cache: bool = True,
                 seed: int | None = None, params: dict | None = None, max_wait: float | None = None) -> Completion:
        """max_wait: raise ratelimit.WaitTooLong instead of blocking longer than this on the limiter."""
        params = dict(params or {})
        if bad := set(params) - PARAMS:
            raise ValueError(f"unsupported LLM params: {sorted(bad)}")
        key = self._key(system, user, seed, params)
        if use_cache and (hit := self._cached(key)):
            out = hit.model_copy(update={"cost_usd": 0.0})
            if self.on_call:
                self.on_call(tag, out, True)
            return out
        self.tracker.check(tag)
        estimate = (len(system) + len(user)) // 4 + 1  # rough chars-per-token; record() corrects it
        for attempt in range(self.max_retries + 1):
            if self.limiter:
                self.limiter.acquire(estimate, max_wait=max_wait)
            try:
                text, i, o, finish = self.transport(self.spec, system, user, seed, params)
            except BaseException as e:
                if self.limiter:
                    self.limiter.record(0)  # the request still counts toward rpm, its tokens do not
                if isinstance(e, ContextOverflow) and self.on_call:  # the trace counts it as a failed call
                    self.on_call(tag, Completion(text="", input_tokens=0, output_tokens=0, cost_usd=0.0,
                                                 finish_reason="context_overflow"), False)
                if not isinstance(e, (RateLimited, OllamaServerError)) or attempt == self.max_retries:
                    raise
                self.sleep(min(2 ** attempt, 60))
                continue
            if self.limiter:
                self.limiter.record(i + o)
            break
        cost = (i * self.spec.input_usd_per_mtok + o * self.spec.output_usd_per_mtok) / 1e6
        self.spent += cost
        self.tracker.charge(cost)
        comp = Completion(text=text, input_tokens=i, output_tokens=o, cost_usd=cost, finish_reason=finish,
                          prompt_estimate=estimate_tokens(system + "\n" + user))
        if use_cache:
            self._mem[key] = comp
            if self.cache_dir:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                (self.cache_dir / f"{key}.json").write_text(comp.model_dump_json())
        if self.on_call:
            self.on_call(tag, comp, False)
        return comp


# Ollama-side failures a CLI reports as a refusal (exit 2, one line, no traceback): review M5
OLLAMA_ERRORS = (OllamaUnavailable, OllamaModelMissing, OllamaBusy, OllamaServerError, ContextOverflow,
                 EmptyCompletion)
