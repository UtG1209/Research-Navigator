"""In-container entry point for ARC: patch search and seminal papers, then run ARC's own CLI.

Usage (inside the ARC container): python -m navigator.systems.arc_entry run --config ... --output /work ...
- researchclaw.literature.search.search_papers{,_multi_query} call the proxy GET /search (PastSearch, date
  filter, request log). ARC imports them lazily inside functions, so patching the module attribute covers
  stage 4 and the stage 8 novelty check (docs/arc-hooks.md section 1).
- researchclaw.data.load_seminal_papers returns [] (seminal injection has no config switch).
- The invented-candidates and placeholder fallbacks cannot be patched cleanly; the host runner fails closed
  (LeakRisk) if any stage-04 candidate is missing from the proxy log.
"""
import json
import os
import sys
import urllib.parse
import urllib.request


def _fetch(query: str, limit: int) -> list[dict]:
    url = os.environ["NAVIGATOR_SEARCH_URL"].rstrip("/") + "/search?" + urllib.parse.urlencode(
        {"q": query, "limit": limit})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=300) as r:
        return json.loads(r.read())  # a proxy error raises: never hand ARC a silent empty result


def install_patches(fetch=_fetch) -> None:
    import researchclaw.data as data
    import researchclaw.literature as lit
    import researchclaw.literature.search as search
    from researchclaw.literature.models import Paper

    def to_paper(p: dict) -> Paper:
        return Paper(paper_id=p["id"], title=p["title"], year=int(p["published"][:4]),
                     abstract=p.get("abstract") or "", doi=p.get("doi") or "", source=p.get("source") or "")

    # sources, year_min and API keys are ignored: PastSearch decides sources and the date window
    def search_papers(query, *, limit=20, **_):
        return [to_paper(p) for p in fetch(query, limit)]

    def search_papers_multi_query(queries, *, limit_per_query=20, **_):
        out, seen, errs = [], set(), []
        for q in queries:
            try:  # one failed query (a source 429 -> proxy 502) must not discard the other queries' papers
                got = search_papers(q, limit=limit_per_query)
            except OSError as e:
                print(f"[navigator] search failed for {q!r}: {e}", file=sys.stderr, flush=True)
                errs.append(e)
                continue
            for p in got:
                if p.paper_id not in seen:
                    seen.add(p.paper_id)
                    out.append(p)
        if errs and len(errs) == len(queries):
            raise errs[0]  # never hand ARC a silent empty result
        return out

    search.search_papers = lit.search_papers = search_papers
    search.search_papers_multi_query = search_papers_multi_query
    data.load_seminal_papers = lambda topic: []


def main(argv: list[str]) -> int:
    install_patches()
    from researchclaw.cli import main as arc_main
    return arc_main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
