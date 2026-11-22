"""The date gate. Every paper that reaches the agent or the future pool passes through here.

Rule: past is published < T; future is T <= published <= scoring_date. A paper dated exactly
T is future. Missing, year-only, month-only or unparseable dates are dropped and logged.
"""
import logging
import re
from collections import Counter
from datetime import date
from itertools import zip_longest

from navigator.loop.trace import emit_tool_call
from navigator.search.cache import SearchCache
from navigator.search.sources import RawPaper, Source, Window, check_window, set_cutoff
from navigator.types import Paper

log = logging.getLogger(__name__)
_FULL = re.compile(r"\d{4}-\d{2}-\d{2}")


def identity(id: str, doi: str | None, title: str) -> str:
    """Normalised identity: lowercased DOI, else arXiv id (no version), else normalised title."""
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip().lower())
    if d.startswith("10.48550/arxiv."):  # arXiv's own DOI
        return "arxiv:" + d.split("arxiv.", 1)[1]
    if d:
        return "doi:" + d
    if id.startswith("arxiv:"):
        return id
    return "title:" + re.sub(r"\W+", " ", title.lower()).strip()


def parse_date(r: RawPaper) -> date | None:
    """A full valid date, else None (and log why)."""
    if not r.published or not _FULL.fullmatch(r.published):
        log.warning("dropped %s (%s): missing or partial date %r", r.id, r.source, r.published)
        return None
    try:
        return date.fromisoformat(r.published)
    except ValueError:
        log.warning("dropped %s (%s): unparseable date %r", r.id, r.source, r.published)
        return None


def fetch(sources: list[Source], cache: SearchCache, query: str, limit: int, window: Window
          ) -> tuple[list[Paper], bool, int]:
    """Query every source (cache first), dedupe across sources keeping the EARLIEST date, THEN apply
    the window, interleave sources round-robin. Returns (papers, all_cache_hits, n_dropped)."""
    check_window(window)
    best: dict[str, tuple[date, int, RawPaper]] = {}
    all_hit, dropped = True, 0
    for i, s in enumerate(sources):
        items = cache.get(s.name, query, window.key(), limit)
        if items is None:
            all_hit = False
            items = [r.model_dump() for r in s.search(query, limit, window)]
            cache.put(s.name, query, window.key(), limit, items)
        for it in items:
            r = RawPaper(**it)
            if (d := parse_date(r)) is None:
                dropped += 1
                continue
            k = identity(r.id, r.doi, r.title)
            if k not in best or d < best[k][0]:
                best[k] = (d, i, r)
    per_source: list[list[Paper]] = [[] for _ in sources]
    for d, i, r in best.values():
        if window.contains(d):
            per_source[i].append(Paper(id=r.id, title=r.title, abstract=r.abstract, published=d,
                                       source=r.source, doi=r.doi))
        else:
            dropped += 1
            log.info("dropped %s (%s): date %s outside window %s", r.id, r.source, d, window.key())
    papers = [p for row in zip_longest(*per_source) for p in row if p is not None]
    return papers, all_hit, dropped


class PastSearch:
    """Agent-side search: only papers with published < T. Plain synchronous, safe to monkeypatch into ARC."""

    def __init__(self, sources: list[Source], T: date, cache: SearchCache, window_lt: date | None = None):
        window_lt = window_lt or T
        if window_lt > T:
            raise ValueError(f"past window must be strictly before T: lt:{window_lt} > T={T}")
        self.sources, self.cache, self.window = sources, cache, Window(lt=window_lt)
        set_cutoff(T)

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
