"""Future paper pool for scoring. Never importable-and-callable from agent code: build() refuses at runtime."""
from datetime import date

from navigator.search.cache import SearchCache
from navigator.search.sources import ForbiddenInAgent, Source, Window, in_agent
from navigator.search.timesplit import fetch, identity, key_terms
from navigator.types import Paper

CAP = 500
PER_QUERY = 100
PAST_LIMIT = 100  # pre-T papers whose key terms extend the topic's query set


class FuturePool:
    def __init__(self, sources: list[Source], T: date, scoring_date: date, cache: SearchCache):
        self.sources, self.cache, self.window = sources, cache, Window(ge=T, le=scoring_date)
        self.past = Window(lt=T)

    def build(self, topic: str, key_terms: list[str]) -> list[Paper]:
        if in_agent():
            raise ForbiddenInAgent("FuturePool.build must never run inside the agent process")
        out, seen, queries = [], set(), [topic, *key_terms]  # fixed, ordered query set: topic first
        # a paper with any pre-T copy (same identity) is not future, even if a later copy is dated after T
        for q in queries:
            seen.update(identity(p.id, p.doi, p.title) for p in fetch(self.sources, self.cache, q, PER_QUERY, self.past)[0])
        for q in queries:
            for p in fetch(self.sources, self.cache, q, PER_QUERY, self.window)[0]:
                if (k := identity(p.id, p.doi, p.title)) not in seen:
                    seen.add(k)
                    out.append(p)
        return out[:CAP]


def topic_pool(future, past, area: str, past_limit: int = PAST_LIMIT) -> tuple[list[Paper], dict]:
    """A topic's future pool from a SYSTEM-INDEPENDENT fixed query set (spec section 6 rev 2): the area name plus the
    10 most frequent key terms of PastSearch.search(area, limit=past_limit). The ONE pool path of both the dev loop
    and the test experiment. Returns (pool, record of how it was built)."""
    if in_agent():
        raise ForbiddenInAgent("topic_pool must never run inside the agent process")
    terms = key_terms(past.search(area, limit=past_limit))
    pool = future.build(area, terms)
    w = getattr(future, "window", None)
    meta = {"queries": [area, *terms], "key_terms": terms, "past_limit": past_limit, "cap": CAP,
            "window": {"ge": w.ge.isoformat(), "le": w.le.isoformat()} if w is not None else None,
            "sources": [type(s).__name__ for s in getattr(future, "sources", [])], "size": len(pool)}
    return pool, meta
