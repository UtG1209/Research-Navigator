"""Append-only stage trace at run_dir/trace.jsonl.

Deliberately has no judge or score fields: the improver reads this trace.
LLM calls reach it through `Tracer.llm_hook(stage)` (pass as `LLM(on_call=...)`).
Other tool calls (PastSearch, Task 4) call `emit_tool_call(stage, {...})`, which
goes to the tracer made active with `with tracer.active():`. Buffered calls and
their cost are folded into the next `record()` for that stage.

Threads: the active tracer is a ContextVar, which does NOT propagate into thread pools (a ThreadPoolExecutor worker
starts with the default context, so emit_tool_call there is a silent no-op). Run the worker under
contextvars.copy_context().run(...) or call tracer.emit directly. emit, the pending buffer and the file append are
guarded by one lock per Tracer, so calls from several threads are not lost or interleaved. record serialises the
line BEFORE taking the stage's pending calls, so a non-serialisable input raises and leaves them buffered.
"""
import contextlib
import contextvars
import json
import logging
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from navigator.llm import Completion


class StageTrace(BaseModel):
    stage: int
    inputs: Any
    outputs: Any
    tool_calls: list[dict]
    cost_usd: float


_active: contextvars.ContextVar["Tracer | None"] = contextvars.ContextVar("tracer", default=None)


class Tracer:
    def __init__(self, run_dir: Path):
        run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "trace.jsonl"
        self._pending: dict[int, list[dict]] = {}
        self._lock = threading.Lock()
        if self.path.exists() and (data := self.path.read_bytes()) and not data.endswith(b"\n"):
            keep = data.rfind(b"\n") + 1
            try:
                json.loads(data[keep:])
            except ValueError:  # a crash mid-write left a fragment; drop it so the next record starts clean
                logging.getLogger(__name__).warning("dropping dangling %d-byte fragment at end of %s",
                                                    len(data) - keep, self.path)
                with self.path.open("r+b") as f:
                    f.truncate(keep)
            else:  # complete record, only its newline was lost
                with self.path.open("ab") as f:
                    f.write(b"\n")

    def emit(self, stage: int, call: dict) -> None:
        with self._lock:
            self._pending.setdefault(stage, []).append(call)

    def llm_hook(self, stage: int):
        def hook(tag: str, comp: Completion, cached: bool) -> None:
            call = {"kind": "llm", "tag": tag, "input_tokens": comp.input_tokens,
                    "output_tokens": comp.output_tokens, "cost_usd": comp.cost_usd, "cached": cached}
            if comp.prompt_estimate is not None:
                call["prompt_est"] = comp.prompt_estimate
            if comp.finish_reason == "context_overflow":  # PromptTooLong / PromptTruncated (D88)
                call["failed"] = "context_overflow"
            self.emit(stage, call)
        return hook

    @contextlib.contextmanager
    def active(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def record(self, stage: int, inputs, outputs, tool_calls: list[dict], cost_usd: float) -> None:
        with self._lock:
            calls = list(tool_calls) + list(self._pending.get(stage, []))
            cost = cost_usd + sum(c["cost_usd"] for c in calls if c.get("kind") == "llm")
            text = StageTrace(stage=stage, inputs=inputs, outputs=outputs, tool_calls=calls,
                              cost_usd=cost).model_dump_json()  # raises here: the pending calls stay buffered
            self._pending.pop(stage, None)
            with self.path.open("a") as f:  # append only; only an unterminated fragment is ever truncated (__init__)
                f.write(text + "\n")  # single write, then flush
                f.flush()


def emit_tool_call(stage: int, call: dict) -> None:
    """For PastSearch: no-op when no tracer is active (also in a thread pool worker: the ContextVar does not
    propagate there, see the module docstring)."""
    if (t := _active.get()) is not None:
        t.emit(stage, call)


def load_trace(run_dir: Path) -> list[StageTrace]:
    p = run_dir / "trace.jsonl"
    if not p.exists():
        return []
    lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
    out = []
    for n, ln in enumerate(lines):
        try:
            out.append(StageTrace.model_validate_json(ln))
        except ValueError:  # pydantic ValidationError is a ValueError
            if n != len(lines) - 1:
                raise
            logging.getLogger(__name__).warning("skipping truncated last trace line in %s", p)
    return out


def context_summary(root: Path) -> str:
    """Largest prompt per ARC stage over every trace.jsonl under root: estimated (characters / 3) and actual
    (input_tokens, Ollama's prompt_eval_count). Printed by the dry runs so the team can size ollama.num_ctx (D89)."""
    est: dict[int, int] = {}
    act: dict[int, int] = {}
    for f in sorted(Path(root).rglob("trace.jsonl")) if Path(root).exists() else []:
        for t in load_trace(f.parent):
            for c in t.tool_calls:
                if c.get("kind") == "llm" and not c.get("cached"):
                    est[t.stage] = max(est.get(t.stage, 0), c.get("prompt_est") or 0)
                    act[t.stage] = max(act.get(t.stage, 0), c.get("input_tokens") or 0)
    return "\n".join(f"stage {s}: max estimated prompt {est[s]}, max actual prompt {act[s]} tokens"
                     for s in sorted(est))
