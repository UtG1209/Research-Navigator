"""Propose 10 landmark pre-T papers per DEV topic from OpenAlex (most cited works matching the area name).

This is a PROPOSAL for the team to review: with --write it writes navigator/topics/key_papers.json with status
"proposed". Raw API responses are scripts/key_papers_raw/. One request per second, no key, generic User-Agent.

  uv run python scripts/propose_key_papers.py                    # no network, nothing written: rebuild the proposal
                                                                 # from the stored raw responses and print changes
  uv run python scripts/propose_key_papers.py --fetch            # query OpenAlex live, print changes, write nothing
  uv run python scripts/propose_key_papers.py --fetch --write    # query live and overwrite the raw files and the
                                                                 # proposal (citation counts drift: not reproducible)
"""
import argparse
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


def _params(area: str, T) -> dict:
    # title_and_abstract.search, not search: full-text search sorted by citations returns off-topic classics
    return {"filter": f"title_and_abstract.search:{area.replace(',', ' ')},"
                      f"to_publication_date:{(T - timedelta(days=1)).isoformat()},type:article|preprint",
            "sort": "cited_by_count:desc", "per_page": 50, "select": SELECT}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scripts/propose_key_papers.py", description=__doc__.split("\n")[0])
    ap.add_argument("--fetch", action="store_true", help="query OpenAlex live (default: the stored raw responses)")
    ap.add_argument("--write", action="store_true", help="write key_papers.json (and the raw files with --fetch)")
    a = ap.parse_args(argv)
    T = yaml.safe_load((ROOT / "navigator/config/base.yaml").read_text())["T"]
    limiter = RateLimiter(1.0) if a.fetch else None
    topics, raw = {}, {}
    for tid in load_split().dev:
        area = topic_area(tid)
        params = _params(area, T)
        if a.fetch:
            text = _get(URL, params, limiter).text  # generic User-Agent, retries 429/5xx with backoff
        elif (RAW / f"{tid}.json").exists():
            text = (RAW / f"{tid}.json").read_text()
        else:
            print(f"{tid}: no stored raw response; rerun with --fetch", file=sys.stderr)
            return 2
        raw[tid] = text
        papers = pick(json.loads(text)["results"], T)
        topics[tid] = {"area": area, "query": {"url": URL, **params}, "papers": papers}
        print(tid, area, len(papers))
    new = {"status": "proposed", "reviewed_by": None, "T": T.isoformat(),
           "method": "OpenAlex works search on the area name, published before T, type article or preprint, "
                     "sorted by cited_by_count, top 10 with a DOI or arXiv id; team must review",
           "topics": topics}
    old = json.loads(OUT.read_text()) if OUT.exists() else {"topics": {}}
    for tid, t in topics.items():
        before = {p["key"] for p in old.get("topics", {}).get(tid, {}).get("papers", [])}
        after = {p["key"] for p in t["papers"]}
        if before != after:
            print(f"{tid}: would add {sorted(after - before)}, drop {sorted(before - after)}")
    if not a.write:
        print("dry run: nothing written (pass --write to write key_papers.json)")
        return 0
    if a.fetch:
        RAW.mkdir(exist_ok=True)
        for tid, text in raw.items():
            (RAW / f"{tid}.json").write_text(text)
    OUT.write_text(json.dumps(new, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
