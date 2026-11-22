"""Egress proxy: the only container with outside access (rule 1).

- GET /search?q=..&limit=..  served here through PastSearch (date filter applied here, not by the agent).
- CONNECT <llm host>:443     tunnelled, but only for LLM_HOSTS.
- everything else            403.
Env: NAVIGATOR_T (YYYY-MM-DD), NAVIGATOR_CACHE (sqlite path), NAVIGATOR_AGENT=1 is set so the agent guard is live.
"""
import ipaddress
import json
import os
import select
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

LLM_HOSTS = frozenset({"api.groq.com", "api.anthropic.com"})
OWN_HOSTS = frozenset({"search-proxy", "localhost"})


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
    if host in LLM_HOSTS:
        return True
    return host in OWN_HOSTS and (path == "/search" or path.startswith("/search?"))


_search = None


def _get_search():
    global _search
    if _search is None:
        from datetime import date

        from navigator.search.cache import SearchCache
        from navigator.search.sources import ArxivSource, OpenAlexSource
        from navigator.search.timesplit import PastSearch

        _search = PastSearch([OpenAlexSource(), ArxivSource()], date.fromisoformat(os.environ["NAVIGATOR_T"]),
                             SearchCache(os.environ.get("NAVIGATOR_CACHE", "/cache/search.sqlite")))
    return _search


class Handler(BaseHTTPRequestHandler):
    def _deny(self, why: str):
        self.send_error(403, why)

    def do_GET(self):
        u = urlparse(self.path)
        host = (self.headers.get("Host") or "").split(":")[0]
        if not is_allowed(host, u.path):
            return self._deny("denied")
        q = parse_qs(u.query)
        try:
            papers = _get_search().search(q["q"][0], int(q.get("limit", ["20"])[0]))
        except Exception as e:  # surface source errors; ARC must not silently fall back to invented papers
            body = json.dumps({"error": str(e)}).encode()
            self.send_response(502)
        else:
            body = json.dumps([p.model_dump(mode="json") if hasattr(p, "model_dump") else vars(p) for p in papers],
                              default=str).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_CONNECT(self):
        host, _, port = self.path.partition(":")
        if port != "443" or not is_allowed(host, ""):
            return self._deny("denied")
        try:
            up = socket.create_connection((host, 443), timeout=15)
        except OSError:
            return self.send_error(502)
        self.send_response(200, "Connection Established")
        self.end_headers()
        pair = [self.connection, up]
        while True:
            r, _, _ = select.select(pair, [], [], 60)
            if not r:
                break
            for s in r:
                data = s.recv(65536)
                if not data:
                    up.close()
                    return
                (up if s is self.connection else self.connection).sendall(data)
        up.close()

    def log_message(self, fmt, *a):  # one line per request on stderr; the container log is the audit trail
        print(self.address_string(), fmt % a, flush=True)


if __name__ == "__main__":
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
