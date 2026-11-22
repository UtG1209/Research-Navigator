"""Future paper pool for scoring. Never importable-and-callable from agent code: build() refuses at runtime."""
import os
from datetime import date

from navigator.search.cache import SearchCache
from navigator.search.sources import Source, Window
from navigator.search.timesplit import fetch
from navigator.types import Paper

CAP = 500
PER_QUERY = 100


class ForbiddenInAgent(RuntimeError):
    pass


class FuturePool:
    def __init__(self, sources: list[Source], T: date, scoring_date: date, cache: SearchCache):
        self.sources, self.cache, self.window = sources, cache, Window(ge=T, le=scoring_date)

    def build(self, topic: str, key_terms: list[str]) -> list[Paper]:
        if os.environ.get("NAVIGATOR_AGENT") == "1":
            raise ForbiddenInAgent("FuturePool.build must never run inside the agent process")
        out, seen = [], set()
        for q in [topic, *key_terms]:  # fixed, ordered query set: topic first
            for p in fetch(self.sources, self.cache, q, PER_QUERY, self.window)[0]:
                if p.id not in seen:
                    seen.add(p.id)
                    out.append(p)
        return out[:CAP]
