"""Egress proxy: the only container with outside access (rule 1).

- GET /healthz               readiness only (no upstream, no log)
- GET /search?q=..&limit=..  served here through PastSearch (date filter applied here, not by the agent).
- GET|POST /llm/v1/*         forwarded to the host LLM shim at NAVIGATOR_SHIM_URL + /v1/* (Authorization dropped).
- everything else            403, including every CONNECT: the ARC side holds no LLM keys and has no LLM route.
Env: NAVIGATOR_T (YYYY-MM-DD), NAVIGATOR_CACHE (sqlite path), NAVIGATOR_AGENT=1 is set so the agent guard is live,
NAVIGATOR_SHIM_URL (e.g. http://host.docker.internal:8765), NAVIGATOR_PROXY_LOG (optional jsonl path: one line
per served search with the papers returned, and one row (no "papers" key, with error/source/status) per failed search; the runner's `retrieved` and leak check read it).
NAVIGATOR_SEARCH_SOURCES (optional, dry runs only): comma list from {openalex, arxiv}; unset = both. Anything else
refuses to start. The cache is keyed per source, so a reduced run never writes under another source's key.
"""
import ipaddress
import json
import os
import threading
from datetime import datetime, timezone
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

OWN_HOSTS = frozenset({"search-proxy", "localhost"})
LLM_PREFIX = "/llm/v1/"


def is_allowed(host: str, path: str) -> bool:
    """Exact host match only. Search hosts (openalex, arxiv, S2) are never reachable directly: only /search here."""
    host = host.strip().lower().rstrip(".")
    if not host or host.startswith("["):
        return False
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    if host.isdigit():  # decimal IP literal
        return False
    if host not in OWN_HOSTS:
        return False
    return path == "/search" or path.startswith("/search?") or path.startswith(LLM_PREFIX)


_search = None
_log_lock = threading.Lock()


def log_search(q: str, limit: int, papers: list[dict]) -> None:
    if path := os.environ.get("NAVIGATOR_PROXY_LOG"):
        with _log_lock, open(path, "a") as f:
            f.write(json.dumps({"q": q, "limit": limit, "papers": papers}, default=str) + "\n")


def log_search_error(q: str, limit: int, e: Exception) -> None:
    """A failed query leaves a row too (no "papers" key): the evidence for a degraded run, never a silent 502."""
    if path := os.environ.get("NAVIGATOR_PROXY_LOG"):
        msg = f"{type(e).__name__}: {e}"
        src = next((n for n in ("openalex", "arxiv", "semanticscholar") if n in msg.lower()), None)
        row = {"q": q, "limit": limit, "error": msg, "source": src, "status": getattr(getattr(e, "response", None),
               "status_code", None), "ts": datetime.now(timezone.utc).isoformat()}
        with _log_lock, open(path, "a") as f:
            f.write(json.dumps(row) + "\n")


def _get_search():
    global _search
    if _search is None:
        from datetime import date

        from navigator.search.cache import SearchCache
        from navigator.search.sources import ArxivSource, OpenAlexSource, parse_sources
        from navigator.search.timesplit import PastSearch

        _search = PastSearch([{"openalex": OpenAlexSource, "arxiv": ArxivSource}[n]()
                             for n in parse_sources(os.environ.get("NAVIGATOR_SEARCH_SOURCES"))], date.fromisoformat(os.environ["NAVIGATOR_T"]),
                             SearchCache(os.environ.get("NAVIGATOR_CACHE", "/cache/search.sqlite")))
    return _search


class Handler(BaseHTTPRequestHandler):
    def _deny(self, why: str):
        self.send_error(403, why)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/healthz":  # readiness probe: no upstream call, no log line, so it never reaches `retrieved`
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        host = (self.headers.get("Host") or "").split(":")[0]
        if not is_allowed(host, u.path):
            return self._deny("denied")
        if u.path.startswith(LLM_PREFIX):
            return self._forward_llm(u)
        q = parse_qs(u.query)
        try:
            query, limit = q["q"][0], int(q.get("limit", ["20"])[0])
            papers = [p.model_dump(mode="json") if hasattr(p, "model_dump") else vars(p)
                      for p in _get_search().search(query, limit)]
            log_search(query, limit, papers)  # logged before sending, so nothing reaches ARC unlogged
        except Exception as e:  # surface source errors; ARC must not silently fall back to invented papers
            if "limit" in locals():  # parsed together with query
                log_search_error(query, limit, e)
            body = json.dumps({"error": str(e)}).encode()
            self.send_response(502)
        else:
            body = json.dumps(papers, default=str).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward_llm(self, u):
        n = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(n) if n else None
        url = os.environ["NAVIGATOR_SHIM_URL"].rstrip("/") + u.path[len("/llm"):] + (f"?{u.query}" if u.query else "")
        req = urllib.request.Request(url, data=data, method=self.command,  # caller headers, incl. auth, dropped
                                     headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=900) as r:
                code, body = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, body = e.code, e.read()
        except OSError as e:
            code, body = 502, json.dumps({"error": {"message": f"shim unreachable: {e}", "type": "proxy"}}).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        u = urlparse(self.path)
        host = (self.headers.get("Host") or "").split(":")[0]
        if not (is_allowed(host, u.path) and u.path.startswith(LLM_PREFIX)):
            return self._deny("denied")
        self._forward_llm(u)

    def do_CONNECT(self):
        self._deny("denied")

    def log_message(self, fmt, *a):  # one line per request on stderr; the container log is the audit trail
        print(self.address_string(), fmt % a, flush=True)


if __name__ == "__main__":
    _get_search()  # fail closed on bad NAVIGATOR_SEARCH_SOURCES before listening
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
