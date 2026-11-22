"""Propose 10 landmark pre-T papers per DEV topic from OpenAlex (most cited works matching the area name).

This is a PROPOSAL for the team to review: it writes navigator/topics/key_papers.json with status "proposed".
Raw API responses go to scripts/key_papers_raw/. One request per second, no key, generic User-Agent.
Usage: uv run python scripts/propose_key_papers.py
"""
import json
import re
import sys
from datetime import timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from navigator.search.sources import RateLimiter, _get  # noqa: E402
from navigator.search.timesplit import identity  # noqa: E402
from navigator.topics.loader import load_split, topic_area  # noqa: E402

RAW = ROOT / "scripts" / "key_papers_raw"
OUT = ROOT / "navigator" / "topics" / "key_papers.json"
URL = "https://api.openalex.org/works"
SELECT = "id,title,doi,publication_date,cited_by_count,type,locations"


def arxiv_id(w: dict) -> str | None:
    doi = (w.get("doi") or "").lower()
    if "10.48550/arxiv." in doi:
        return doi.split("arxiv.", 1)[1]
    for loc in w.get("locations") or []:
        m = re.search(r"arxiv\.org/(?:abs|pdf)/([^/?#]+?)(?:v\d+)?(?:\.pdf)?$", loc.get("landing_page_url") or "")
        if m:
            return m.group(1)
    return None


def pick(results: list[dict], T, n: int = 10) -> list[dict]:
    out, seen = [], set()
    for w in results:
        d, aid = w.get("publication_date") or "", arxiv_id(w)
        doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", (w.get("doi") or "").lower()) or None
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) or d >= T.isoformat() or not (doi or aid):
            continue
        key = identity(f"arxiv:{aid}" if aid else w["id"], doi, w.get("title") or "")
        tkey = re.sub(r"\W+", " ", (w.get("title") or "").lower()).strip()
        if key in seen or tkey in seen:
            continue
        seen |= {key, tkey}
        out.append({"key": key, "openalex_id": w["id"], "title": w.get("title"), "doi": doi, "arxiv_id": aid,
                    "publication_date": d, "cited_by_count": w.get("cited_by_count")})
        if len(out) == n:
            break
    return out


def main() -> None:
    T = yaml.safe_load((ROOT / "navigator/config/base.yaml").read_text())["T"]
    RAW.mkdir(exist_ok=True)
    limiter = RateLimiter(1.0)
    topics = {}
    for tid in load_split().dev:
        area = topic_area(tid)
        # title_and_abstract.search, not search: full-text search sorted by citations returns off-topic classics
        params = {"filter": f"title_and_abstract.search:{area.replace(',', ' ')},"
                            f"to_publication_date:{(T - timedelta(days=1)).isoformat()},type:article|preprint",
                  "sort": "cited_by_count:desc", "per_page": 50, "select": SELECT}
        r = _get(URL, params, limiter)  # generic User-Agent, retries 429/5xx with backoff
        (RAW / f"{tid}.json").write_text(r.text)
        papers = pick(r.json()["results"], T)
        topics[tid] = {"area": area, "query": {"url": URL, **params}, "papers": papers}
        print(tid, area, len(papers))
    OUT.write_text(json.dumps({"status": "proposed", "reviewed_by": None, "T": T.isoformat(),
                               "method": "OpenAlex works search on the area name, published before T, "
                                         "type article or preprint, sorted by cited_by_count, top 10 with "
                                         "a DOI or arXiv id; team must review",
                               "topics": topics}, indent=2) + "\n")


if __name__ == "__main__":
    main()
