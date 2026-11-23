"""Condition S: one LLM call over the papers condition A retrieved, listing up to 10 research gaps."""
import logging

from navigator.config.loader import Config
from navigator.systems.arc_runner import REPAIR_SYSTEM, GapParseError, LeakRisk, parse_gaps
from navigator.systems.factory import ROOT
from navigator.types import Gap, Paper

log = logging.getLogger(__name__)
SYSTEM = (ROOT / "navigator/systems/prompts/single_prompt.txt").read_text()
MAX_PAPERS, ABSTRACT_CHARS, TEMPERATURE = 60, 1200, 0.7


def run_S(topic: str, papers: list[Paper], llm, *, cfg: Config, max_papers: int = MAX_PAPERS,
          abstract_chars: int = ABSTRACT_CHARS, seed: int | None = None, use_cache: bool = True) -> list[Gap]:
    """Papers are sorted by id, the first max_papers kept, abstracts cut to abstract_chars: deterministic. T is the
    passed run config's (required: never a silent reload of base.yaml). The repair call uses the same sampling params
    and seed as the first call; it differs only in its system prompt (REPAIR_SYSTEM), its input (the bad reply) and
    use_cache=False (a repair is never served from the cache)."""
    T = cfg.T
    if late := [p for p in papers if p.published >= T]:
        log.error("dropping %d paper(s) not strictly before T: %s", len(late), [p.id for p in late])
        raise LeakRisk(f"{len(late)} paper(s) published on or after T reached the S prompt")
    kept = sorted(papers, key=lambda p: p.id)[:max_papers]
    body = "\n\n".join(f"Title: {p.title}\nAbstract: {p.abstract[:abstract_chars]}" for p in kept)
    user = f"Topic: {topic}\n\nPapers:\n\n{body}"
    params = {"response_format": {"type": "json_object"}, "temperature": TEMPERATURE}
    text = llm.complete(SYSTEM, user, tag="S", seed=seed, use_cache=use_cache, params=params).text
    try:
        return parse_gaps(text)[0]
    except GapParseError:
        fixed = llm.complete(REPAIR_SYSTEM, text, tag="S-repair", seed=seed, use_cache=False, params=params).text
        return parse_gaps(fixed)[0]  # raises GapParseError
