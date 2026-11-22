import hashlib
import json
import threading
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from navigator.config.loader import Budgets, ModelSpec


class BudgetExceeded(RuntimeError):
    pass


class RateLimited(RuntimeError):
    """Raised by a transport on HTTP 429."""


class Completion(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


# transport(spec, system, user, seed) -> (text, input_tokens, output_tokens)
Transport = Callable[[ModelSpec, str, str, int | None], tuple[str, int, int]]


def default_transport(spec: ModelSpec, system: str, user: str, seed: int | None):
    """Real provider call. Unverified live: no API keys were available when written."""
    if spec.provider == "groq":
        import groq

        try:
            r = groq.Groq().chat.completions.create(
                model=spec.model, seed=seed,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        except groq.RateLimitError as e:
            raise RateLimited() from e
        return r.choices[0].message.content or "", r.usage.prompt_tokens, r.usage.completion_tokens
    import anthropic

    try:
        r = anthropic.Anthropic().messages.create(
            model=spec.model, max_tokens=8192, system=system,
            messages=[{"role": "user", "content": user}])
    except anthropic.RateLimitError as e:
        raise RateLimited() from e
    return "".join(b.text for b in r.content if b.type == "text"), r.usage.input_tokens, r.usage.output_tokens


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

    def _key(self, system, user, seed) -> str:
        raw = json.dumps([self.spec.provider, self.spec.model, system, user, seed])
        return hashlib.sha256(raw.encode()).hexdigest()

    def _cached(self, key: str) -> Completion | None:
        if key in self._mem:
            return self._mem[key]
        if self.cache_dir and (p := self.cache_dir / f"{key}.json").exists():
            return Completion.model_validate_json(p.read_text())
        return None

    def complete(self, system: str, user: str, *, tag: str, use_cache: bool = True,
                 seed: int | None = None) -> Completion:
        key = self._key(system, user, seed)
        if use_cache and (hit := self._cached(key)):
            out = hit.model_copy(update={"cost_usd": 0.0})
            if self.on_call:
                self.on_call(tag, out, True)
            return out
        self.tracker.check(tag)
        estimate = (len(system) + len(user)) // 4 + 1  # rough chars-per-token; record() corrects it
        for attempt in range(self.max_retries + 1):
            if self.limiter:
                self.limiter.acquire(estimate)
            try:
                text, i, o = self.transport(self.spec, system, user, seed)
            except BaseException as e:
                if self.limiter:
                    self.limiter.record(0)  # the request still counts toward rpm, its tokens do not
                if not isinstance(e, RateLimited) or attempt == self.max_retries:
                    raise
                self.sleep(min(2 ** attempt, 60))
                continue
            if self.limiter:
                self.limiter.record(i + o)
            break
        cost = (i * self.spec.input_usd_per_mtok + o * self.spec.output_usd_per_mtok) / 1e6
        self.spent += cost
        self.tracker.charge(cost)
        comp = Completion(text=text, input_tokens=i, output_tokens=o, cost_usd=cost)
        if use_cache:
            self._mem[key] = comp
            if self.cache_dir:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                (self.cache_dir / f"{key}.json").write_text(comp.model_dump_json())
        if self.on_call:
            self.on_call(tag, comp, False)
        return comp
