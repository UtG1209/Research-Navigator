"""Append-only stage trace at run_dir/trace.jsonl.

Deliberately has no judge or score fields: the improver reads this trace.
LLM calls reach it through `Tracer.llm_hook(stage)` (pass as `LLM(on_call=...)`).
Other tool calls (PastSearch, Task 4) call `emit_tool_call(stage, {...})`, which
goes to the tracer made active with `with tracer.active():`. Buffered calls and
their cost are folded into the next `record()` for that stage.
"""
import contextlib
import contextvars
import json
import logging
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
        self._pending.setdefault(stage, []).append(call)

    def llm_hook(self, stage: int):
        def hook(tag: str, comp: Completion, cached: bool) -> None:
            self.emit(stage, {"kind": "llm", "tag": tag, "input_tokens": comp.input_tokens,
                              "output_tokens": comp.output_tokens, "cost_usd": comp.cost_usd, "cached": cached})
        return hook

    @contextlib.contextmanager
    def active(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)

    def record(self, stage: int, inputs, outputs, tool_calls: list[dict], cost_usd: float) -> None:
        calls = list(tool_calls) + self._pending.pop(stage, [])
        cost = cost_usd + sum(c["cost_usd"] for c in calls if c.get("kind") == "llm")
        line = StageTrace(stage=stage, inputs=inputs, outputs=outputs, tool_calls=calls, cost_usd=cost)
        with self.path.open("a") as f:  # append only; only an unterminated fragment is ever truncated (__init__)
            f.write(line.model_dump_json() + "\n")  # single write, then flush
            f.flush()


def emit_tool_call(stage: int, call: dict) -> None:
    """For PastSearch: no-op when no tracer is active."""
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
