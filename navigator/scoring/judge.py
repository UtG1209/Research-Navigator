"""LLM judge: integer alignment 1-10 between a gap and each candidate paper. Scoring only; refuses to run in the agent.

- Array mode (default): one call per gap scores all candidates as a JSON object keyed by candidate id.
  Pair mode: one call per candidate, same prompt; exists to validate array mode (Task 12).
- Candidates are sorted by paper id, then shuffled with random.Random(seed), seed = first 8 bytes of
  sha256(gap text + NUL + ids joined by NUL). Same gap and candidate set -> same order, whatever the input order.
- The prompt shows local ids c1..cN (shuffled order), never the real paper ids: arXiv ids encode the month.
  It never shows dates, the system, the cutoff or the study.
- Calls: tag "judge", temperature 0, use_cache=True. The first attempt uses seed 0, the single retry seed 1,
  so the retry is a distinct cache key (a cached malformed reply is not replayed) and both stay reproducible.
- Parsing is strict: a JSON object (one surrounding code fence tolerated), every id exactly once, no extra
  ids, values ints 1-10 (bool, float, string, null rejected). Malformed after one retry -> ok=False, best=None.
"""
import hashlib
import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.types import Gap, Paper

PROMPT_PATH = Path(__file__).with_name("judge_prompt.txt")
_header, _, SYSTEM = PROMPT_PATH.read_text().partition("\n")
PROMPT_VERSION = _header.split()[-1]  # header line: "# judge_prompt v1"
ABSTRACT_CHARS = 1200
_MAX_TOKENS = {"array": 400, "pair": 30}


class JudgeResult(BaseModel):
    scores: dict[str, int]  # real paper id -> 1..10
    best: int | None
    ok: bool
    prompt_version: str
    mode: str


def _guard(name: str) -> None:
    if in_agent():
        raise ForbiddenInAgent(f"{name} must never run inside the agent process")


def shuffled(gap: Gap, candidates: list[Paper]) -> list[Paper]:
    cands = sorted(candidates, key=lambda p: p.id)
    raw = "\0".join([gap.text, *(p.id for p in cands)]).encode()
    random.Random(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")).shuffle(cands)
    return cands


def render(gap: Gap, candidates: list[Paper]) -> tuple[str, str]:
    """(system, user) for candidates in the given order, labelled c1..cN."""
    _guard("judge render")
    blocks = [f"id: c{i}\ntitle: {p.title.strip()}\nabstract: {p.abstract.strip()[:ABSTRACT_CHARS]}"
              for i, p in enumerate(candidates, 1)]
    return SYSTEM.strip(), f"Gap:\n{gap.text.strip()}\n\nCandidates:\n\n" + "\n\n".join(blocks)


def _no_dups(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k}")
        out[k] = v
    return out


def parse(text: str, ids: list[str]) -> dict[str, int] | None:
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else ""
        t = t.removesuffix("```").strip()
    try:
        obj = json.loads(t, object_pairs_hook=_no_dups)
    except ValueError:
        return None
    if not isinstance(obj, dict) or set(obj) != set(ids):
        return None
    if not all(type(v) is int and 1 <= v <= 10 for v in obj.values()):
        return None
    return obj


def _call(gap: Gap, cands: list[Paper], llm, mode: str) -> dict[str, int] | None:
    """Scores keyed by real paper id, or None after one failed retry."""
    system, user = render(gap, cands)
    local = [f"c{i}" for i in range(1, len(cands) + 1)]
    for seed in (0, 1):
        r = llm.complete(system, user, tag="judge", use_cache=True, seed=seed,
                         params={"temperature": 0, "max_tokens": _MAX_TOKENS[mode]})
        if (got := parse(r.text, local)) is not None:
            return {p.id: got[c] for c, p in zip(local, cands)}
    return None


def judge_gap(gap: Gap, candidates: list[Paper], llm, mode: Literal["array", "pair"] = "array") -> JudgeResult:
    _guard("judge_gap")
    if mode not in _MAX_TOKENS:
        raise ValueError(f"unknown judge mode {mode!r}")
    if len({p.id for p in candidates}) != len(candidates):
        raise ValueError("duplicate candidate ids")
    fail = JudgeResult(scores={}, best=None, ok=False, prompt_version=PROMPT_VERSION, mode=mode)
    scores: dict[str, int] = {}
    groups = [shuffled(gap, candidates)] if mode == "array" else [[p] for p in shuffled(gap, candidates)]
    for g in groups if candidates else []:
        if (got := _call(gap, g, llm, mode)) is None:
            return fail
        scores.update(got)
    return JudgeResult(scores=scores, best=max(scores.values(), default=None), ok=True,
                       prompt_version=PROMPT_VERSION, mode=mode)
