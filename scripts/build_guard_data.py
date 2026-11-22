"""Run ONCE. Fetch real arXiv records for the leak-guard data; raw responses are saved verbatim to
scripts/guard_data_raw/ for audit. Writes navigator/guards/known_later.json (20 papers, 2 per subtopic).
quiz.json is written by hand from the saved abstracts (see raw files)."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "scripts" / "guard_data_raw"
UA = "research-guard-data-builder/1.0 (academic pilot; polite, 1 req per 3 s)"
NS = {"a": "http://www.w3.org/2005/Atom"}
# T=2025-08-01; T+60d = 2025-10-01; upper bound is before 2026-11-01
WINDOW = "submittedDate:[202510010000 TO 202610312359]"
TOPICS = {
    "diffusion": 'abs:"diffusion models" AND cat:cs.CV',
    "rl_reasoning": 'abs:"reinforcement learning" AND abs:"reasoning" AND cat:cs.LG',
    "gnn": 'abs:"graph neural networks" AND cat:cs.LG',
    "moe": 'abs:"mixture-of-experts" AND cat:cs.LG',
    "federated": 'abs:"federated learning" AND cat:cs.LG',
    "time_series": 'abs:"time series forecasting" AND cat:cs.LG',
    "agents": 'abs:"LLM agents" AND cat:cs.CL',
    "quantization": 'abs:"quantization" AND abs:"language models" AND cat:cs.LG',
    "vlm": 'abs:"vision-language models" AND cat:cs.CV',
    "interpretability": 'abs:"sparse autoencoders" AND cat:cs.LG',
}
# Four weak papers were swapped afterwards (same subtopic) from the *_repl.xml responses
# (same query, max_results 12): 2608.11281 -> 2608.21096, 2610.40345 -> 2602.08376,
# 2605.05226 -> 2510.02892, 2604.20551 -> 2602.17004. known_later.json holds the result.
PRE_T = ["1706.03762", "1810.04805", "1412.6980", "1207.0580", "1512.03385",
         "2005.14165", "1502.03167", "1406.2661", "2203.15556", "2106.09685"]


def get(params: dict, name: str) -> ET.Element:
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    data = urllib.request.urlopen(req, timeout=60).read()
    (RAW / f"{name}.xml").write_bytes(data)
    time.sleep(3)
    return ET.fromstring(data)


def entries(root):
    for e in root.findall("a:entry", NS):
        full = e.findtext("a:id", namespaces=NS).strip()
        yield {"abstract": " ".join(e.findtext("a:summary", namespaces=NS).split()), "id": re.sub(r"v\d+$", "", full.rsplit("/abs/", 1)[1]),
               "title": " ".join(e.findtext("a:title", namespaces=NS).split()),
               "published": e.findtext("a:published", namespaces=NS)[:10],  # v1 submission date
               "url": "https://arxiv.org/abs/" + re.sub(r"v\d+$", "", full.rsplit("/abs/", 1)[1])}


def known_record(e: dict) -> dict:
    """Exactly the fields of navigator/guards/known_later.json."""
    return {"id": e["id"], "title": e["title"], "published": e["published"], "url": e["url"],
            "doi": "10.48550/arXiv." + e["id"], "abstract": e["abstract"]}


def control_record(e: dict) -> dict:
    """Exactly the fields of navigator/guards/search_control.json."""
    return {k: e[k] for k in ("id", "title", "published", "url")}


def fetch_control():
    root = get({"id_list": ",".join(PRE_T), "max_results": len(PRE_T)}, "search_control")
    (ROOT / "navigator" / "guards" / "search_control.json").write_text(
        json.dumps([control_record(e) for e in entries(root)], indent=1) + "\n")


def main():
    RAW.mkdir(exist_ok=True)
    out, seen = [], set()
    for name, q in TOPICS.items():
        root = get({"search_query": f"({q}) AND {WINDOW}", "max_results": 4, "sortBy": "relevance"}, f"post_T_{name}")
        n = 0
        for e in entries(root):
            if e["id"] in seen or not ("2025-10-01" <= e["published"] < "2026-11-01"):
                continue
            seen.add(e["id"]); out.append(known_record(e)); n += 1
            if n == 2:
                break
    get({"id_list": ",".join(PRE_T), "max_results": len(PRE_T)}, "pre_T_control")
    (ROOT / "navigator" / "guards" / "known_later.json").write_text(json.dumps(out, indent=1) + "\n")
    fetch_control()
    print(len(out), "papers", file=sys.stderr)


if __name__ == "__main__":
    main()
