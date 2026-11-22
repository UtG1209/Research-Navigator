"""The date gate. Every paper that reaches the agent or the future pool passes through here.

Rule: past is published < T; future is T <= published <= scoring_date. A paper dated exactly
T is future. Missing, year-only, month-only or unparseable dates are dropped and logged.
"""
import logging
import re
from collections import Counter
from datetime import date

from navigator.loop.trace import emit_tool_call
from navigator.search.cache import SearchCache
from navigator.search.sources import RawPaper, Source, Window
from navigator.types import Paper

log = logging.getLogger(__name__)
_FULL = re.compile(r"\d{4}-\d{2}-\d{2}")


def to_paper(r: RawPaper, window: Window) -> Paper | None:
    """Return a Paper if r has a full valid date inside window, else None (and log why)."""
    if not r.published or not _FULL.fullmatch(r.published):
        log.warning("dropped %s (%s): missing or partial date %r", r.id, r.source, r.published)
        return None
    try:
        d = date.fromisoformat(r.published)
    except ValueError:
        log.warning("dropped %s (%s): unparseable date %r", r.id, r.source, r.published)
        return None
    if not window.contains(d):
        log.info("dropped %s (%s): date %s outside window %s", r.id, r.source, d, window.key())
        return None
    return Paper(id=r.id, title=r.title, abstract=r.abstract, published=d, source=r.source, doi=r.doi)


def fetch(sources: list[Source], cache: SearchCache, query: str, limit: int, window: Window
          ) -> tuple[list[Paper], bool, int]:
    """Query every source (cache first), re-check dates, dedupe. Returns (papers, all_cache_hits, n_dropped)."""
    papers, seen, dropped, all_hit = [], set(), 0, True
    for s in sources:
        items = cache.get(s.name, query, window.key(), limit)
        if items is None:
            all_hit = False
            items = [r.model_dump() for r in s.search(query, limit, window)]
            cache.put(s.name, query, window.key(), limit, items)
        for it in items:
            p = to_paper(RawPaper(**it), window)
            if p is None:
                dropped += 1
                continue
            k = (p.doi or "").lower() or re.sub(r"\W+", " ", p.title.lower()).strip() or p.id
            if k not in seen:
                seen.add(k)
                papers.append(p)
    return papers, all_hit, dropped


class PastSearch:
    """Agent-side search: only papers with published < T. Plain synchronous, safe to monkeypatch into ARC."""

    def __init__(self, sources: list[Source], T: date, cache: SearchCache, window_lt: date | None = None):
        window_lt = window_lt or T
        if window_lt > T:
            raise ValueError(f"past window must be strictly before T: lt:{window_lt} > T={T}")
        self.sources, self.cache, self.window = sources, cache, Window(lt=window_lt)

    def search(self, query: str, limit: int = 20, stage: int | None = None) -> list[Paper]:
        papers, hit, dropped = fetch(self.sources, self.cache, query, limit, self.window)
        papers = papers[:limit]
        if stage is not None:
            emit_tool_call(stage, {"kind": "search", "query": query, "n_results": len(papers),
                                   "cache_hit": hit, "n_dropped_date": dropped})
        return papers


_STOP = frozenset("""a about above after again all also an and any are as at be been being below but by can could did do
does for from had has have he her here his how i if in into is it its may more most no not of on or our out over she should
so some such than that the their them then there these they this those through to under up use used using was we were what
when which while who will with would you based via new approach method methods paper study results show shown propose
proposed present between both each other only very""".split())


def key_terms(papers: list[Paper], n: int = 10) -> list[str]:
    """Top-n unigrams and bigrams by raw term frequency over titles and abstracts.

    shortcut: plain frequency with a small stopword list; pool quality may need tuning
    (e.g. tf-idf against a background corpus) once real topics are run.
    """
    counts: Counter[str] = Counter()
    for p in papers:
        toks = [t for t in re.findall(r"[a-z][a-z\-]+", f"{p.title} {p.abstract}".lower())
                if len(t) > 2 and t not in _STOP]
        counts.update(toks)
        counts.update(f"{a} {b}" for a, b in zip(toks, toks[1:]))
    return [t for t, _ in counts.most_common(n)]
