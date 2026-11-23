"""LLM judge: integer alignment 1-10 between a gap and each candidate paper. Scoring only; refuses to run in the agent.

- Array mode (default): one call per gap scores all candidates as a JSON object keyed by candidate id.
  Pair mode: one call per candidate, same prompt; exists to validate array mode (Task 12).
- Candidates are sorted by paper id, then shuffled with random.Random(seed), seed = first 8 bytes of
  sha256(gap text + NUL + ids joined by NUL). Same gap and candidate set -> same order, whatever the input order.
- The prompt shows local ids c1..cN (shuffled order), never the real paper ids: arXiv ids encode the month.
  It never shows dates, the system, the cutoff or the study.
- Inserted text is data: the gap goes in <gap>...</gap> (clipped to 600 chars, logged), each candidate in
  <paper id="cN"><title>..</title><abstract>..</abstract></paper>. Every "<" and ">" in inserted text (gap,
  titles, abstracts) becomes a space before the template tags are added, so nothing can close, open or
  reassemble a tag. The prompt says tag contents are never instructions. A gap that is blank or tags-only
  (has_content) is never sent: ok=False, no call, warning logged.
- Calls: tag "judge", temperature 0, use_cache=True. The live Anthropic transport ignores the LLM seed, so the
  single retry is made different in content: the user message gets RETRY_LINE appended and the candidates are
  shuffled with shuffle seed + 1. It is a distinct request and cache key, and still deterministic.
- Parsing is strict: a JSON object (one surrounding code fence tolerated), every id exactly once, no extra
  ids, values ints 1-10 (bool, float, string, null rejected). Malformed after one retry -> ok=False, best=None.
"""
import hashlib
import json
import logging
import random
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.types import Gap, Paper

PROMPT_PATH = Path(__file__).with_name("judge_prompt.txt")
_PROMPT_BYTES = PROMPT_PATH.read_bytes()
PROMPT_SHA256 = hashlib.sha256(_PROMPT_BYTES).hexdigest()  # of the prompt text this process actually uses
_header, _, SYSTEM = _PROMPT_BYTES.decode().partition("\n")
PROMPT_VERSION = _header.split()[-1]  # header line: "# judge_prompt v1"
# anchor lines ("1 = unrelated", ...) read from the prompt itself, so the labeling CLI shows exactly what the judge sees
RUBRIC = tuple(line for line in SYSTEM.splitlines() if re.fullmatch(r"\d+ = .+", line))
ABSTRACT_CHARS = 1200
GAP_CHARS = 600
RETRY_LINE = "Your previous reply was not valid. Reply with the JSON object only, one integer 1-10 per candidate id, no other text."
log = logging.getLogger(__name__)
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


def shuffled(gap: Gap, candidates: list[Paper], offset: int = 0) -> list[Paper]:
    cands = sorted(candidates, key=lambda p: p.id)
    raw = "\0".join([gap.text, *(p.id for p in cands)]).encode()
    random.Random(int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") + offset).shuffle(cands)
    return cands


def clean(text: str) -> str:
    """Inserted text with every angle bracket replaced by a space (no regex tag stripping to reassemble)."""
    return text.replace("<", " ").replace(">", " ").strip()


def clip_gap(text: str) -> str:
    """The gap text the judge sees, before cleaning: stripped, first GAP_CHARS characters."""
    return text.strip()[:GAP_CHARS]


def has_content(text: str) -> bool:
    """False for a gap that is blank or only tags (e.g. "<gap></gap>") within the clipped text the judge sees.
    Decides sending only; never builds prompt text. Clipping first bounds the quadratic loop to GAP_CHARS."""
    text, prev = clip_gap(text), None
    while prev != text:  # repeat so nested tricks like "<<a>b>" are removed too
        prev, text = text, re.sub(r"<[^<>]*>", "", text)
    return bool(clean(text))


def judge_view(gap_text: str, title: str, abstract: str) -> tuple[str, str, str]:
    """Exactly the gap, title and abstract text the judge is shown (clipped and cleaned); the labeling CLI uses it too."""
    return clean(clip_gap(gap_text)), clean(title), clean(abstract)[:ABSTRACT_CHARS]


def render(gap: Gap, candidates: list[Paper]) -> tuple[str, str]:
    """(system, user) for candidates in the given order, labelled c1..cN."""
    _guard("judge render")
    t = gap.text.strip()
    if len(t) > GAP_CHARS:
        log.warning("judge: gap text clipped from %d to %d chars", len(t), GAP_CHARS)
    g = judge_view(gap.text, "", "")[0]
    views = [judge_view("", p.title, p.abstract) for p in candidates]
    blocks = [f'<paper id="c{i}">\n<title>{t}</title>\n<abstract>{a}</abstract>\n</paper>'
              for i, (_, t, a) in enumerate(views, 1)]
    return SYSTEM.strip(), f"<gap>{g}</gap>\n\nCandidates:\n\n" + "\n\n".join(blocks)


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
    local = [f"c{i}" for i in range(1, len(cands) + 1)]
    for attempt in (0, 1):
        order = shuffled(gap, cands, attempt)
        system, user = render(gap, order)
        if attempt:
            user += "\n\n" + RETRY_LINE
        r = llm.complete(system, user, tag="judge", use_cache=True,
                         params={"temperature": 0, "max_tokens": _MAX_TOKENS[mode]})
        if (got := parse(r.text, local)) is not None:
            return {p.id: got[c] for c, p in zip(local, order)}
    return None


def empty_gap_result(gap: Gap, mode: str) -> JudgeResult:
    log.warning("judge: gap text is empty after cleaning, not sent (rank %s)", gap.rank)
    return JudgeResult(scores={}, best=None, ok=False, prompt_version=PROMPT_VERSION, mode=mode)


def judge_gap(gap: Gap, candidates: list[Paper], llm, mode: Literal["array", "pair"] = "array") -> JudgeResult:
    _guard("judge_gap")
    if not has_content(gap.text):
        return empty_gap_result(gap, mode)
    return _judge_checked(gap, candidates, llm, mode)


def _judge_checked(gap: Gap, candidates: list[Paper], llm, mode: str = "array") -> JudgeResult:
    """judge_gap for a gap whose has_content was already checked by the caller (computed once per gap). Private:
    only judge_gap and scoring/metrics._best call it, each right after its own has_content check."""
    _guard("judge_gap")
    if mode not in _MAX_TOKENS:
        raise ValueError(f"unknown judge mode {mode!r}")
    if len({p.id for p in candidates}) != len(candidates):
        raise ValueError("duplicate candidate ids")
    if not candidates:
        return JudgeResult(scores={}, best=None, ok=True, prompt_version=PROMPT_VERSION, mode=mode)
    scores: dict[str, int] = {}
    groups = [candidates] if mode == "array" else [[p] for p in shuffled(gap, candidates)]
    for g in groups:
        if (got := _call(gap, g, llm, mode)) is None:
            return JudgeResult(scores={}, best=None, ok=False, prompt_version=PROMPT_VERSION, mode=mode)
        scores.update(got)
    return JudgeResult(scores=scores, best=max(scores.values()), ok=True, prompt_version=PROMPT_VERSION, mode=mode)
