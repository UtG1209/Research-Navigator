"""Future paper pool for scoring. Never importable-and-callable from agent code: build() refuses at runtime."""
from datetime import date

from navigator.search.cache import SearchCache
from navigator.search.sources import ForbiddenInAgent, Source, Window, in_agent
from navigator.search.timesplit import fetch, identity
from navigator.types import Paper

CAP = 500
PER_QUERY = 100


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
