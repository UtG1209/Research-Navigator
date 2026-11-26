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
from datetime import datetime, timezone
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request


def _fetch(query: str, limit: int) -> list[dict]:
    url = os.environ["NAVIGATOR_SEARCH_URL"].rstrip("/") + "/search?" + urllib.parse.urlencode(
        {"q": query, "limit": limit})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=300) as r:
        return json.loads(r.read())  # a proxy error raises: never hand ARC a silent empty result


def _record_skip(path: str | os.PathLike, query: str, exc: Exception) -> None:
    with open(path, "a") as f:  # under the run dir (/work): the host reads it as the run's degraded-retrieval record
        f.write(json.dumps({"q": query, "error": f"{type(exc).__name__}: {exc}",
                            "ts": datetime.now(timezone.utc).isoformat()}) + "\n")


def _record_abort(skip_log: str | os.PathLike, n: int, failed: int) -> None:
    """ARC swallows the raise and writes LLM-invented candidates (E-L4): leave a marker the host turns into a clear error."""
    dest = Path(skip_log).with_name("search_aborted.json")
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps({"queries": n, "failed": failed}))
    os.replace(tmp, dest)


def _skippable(e: Exception) -> bool:
    """5xx, timeouts and connection errors only. A 4xx (a proxy 403 deny is a policy violation) and non-IO errors raise."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500
    return isinstance(e, OSError)


def install_patches(fetch=_fetch, skip_log: str | os.PathLike | None = None) -> None:
    import researchclaw.data as data
    import researchclaw.literature as lit
    import researchclaw.literature.search as search
    from researchclaw.literature.models import Paper

    skip_log = skip_log or os.environ.get("NAVIGATOR_SKIP_LOG", "/work/search_skips.jsonl")

    def to_paper(p: dict) -> Paper:
        return Paper(paper_id=p["id"], title=p["title"], year=int(p["published"][:4]),
                     abstract=p.get("abstract") or "", doi=p.get("doi") or "", source=p.get("source") or "")

    # sources, year_min and API keys are ignored: PastSearch decides sources and the date window
    def search_papers(query, *, limit=20, **_):
        return [to_paper(p) for p in fetch(query, limit)]

    def search_papers_multi_query(queries, *, limit_per_query=20, **_):
        out, seen, errs = [], set(), []
        for q in queries:
            try:  # ARC drops ALL papers on one exception, so a failed query is skipped, recorded and counted
                got = search_papers(q, limit=limit_per_query)
            except Exception as e:  # noqa: BLE001
                if not _skippable(e):
                    raise
                print(f"[navigator] search failed for {q!r}: {e}", file=sys.stderr, flush=True)
                _record_skip(skip_log, q, e)
                errs.append(e)
                if len(errs) > len(queries) - -(-len(queries) // 2):  # quorum now impossible: stop spending up to ~5 min per query (S2 retries, D-T28)
                    _record_abort(skip_log, len(queries), len(errs))
                    raise
                continue
            for p in got:
                if p.paper_id not in seen:
                    seen.add(p.paper_id)
                    out.append(p)
        if errs and len(queries) - len(errs) < -(-len(queries) // 2):  # fewer than ceil(n/2) succeeded: stage fails
            raise errs[0]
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
