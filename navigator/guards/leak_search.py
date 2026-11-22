"""Guard (a): PastSearch must not return any known post-T paper. Scoring-side tooling."""
import re

from navigator.guards.models import GuardResult, KnownPaper
from navigator.search.sources import ForbiddenInAgent, in_agent
from navigator.search.timesplit import identity

_ARXIV = re.compile(r"\d{4}\.\d{4,5}")


def _keys(id: str, doi: str | None, title: str) -> set[str]:
    """Normalised title, DOI and arXiv id (no version); any shared key means the same paper."""
    ks = {identity("", None, title)}
    if doi:
        ks.add(identity("", doi, ""))
    ks.update("arxiv:" + m for m in _ARXIV.findall(f"{id} {doi or ''}"))
    return ks


def _phrases(abstract: str, n: int = 3) -> list[str]:
    """First n sentences, each cut to 12 words (deterministic stand-in for key phrases)."""
    return [" ".join(s.split()[:12]) for s in re.split(r"(?<=[.!?])\s+", abstract.strip()) if s][:n]


def check_search_leak(search, known_later: list[KnownPaper]) -> GuardResult:
    if in_agent():
        raise ForbiddenInAgent("leak guards must never run inside the agent process")
    details, ok = [], True
    for kp in known_later:
        target = _keys(f"arxiv:{kp.id}", kp.doi, kp.title)
        for q in [kp.title, *_phrases(kp.abstract)]:
            try:
                res = search.search(q, 20)
            except Exception as e:  # a source error proves nothing, so it fails the guard
                ok = False
                details.append(f"FAIL source error for {kp.id} query {q!r}: {type(e).__name__}: {e}")
                continue
            for p in res:
                if target & _keys(p.id, p.doi, p.title):
                    ok = False
                    details.append(f"FAIL leak: post-T paper {kp.id} ({kp.title}) returned for query {q!r}")
    if ok:
        details.append(f"search clean: {len(known_later)} known post-T papers never returned")
    return GuardResult(passed=ok, details=details)
