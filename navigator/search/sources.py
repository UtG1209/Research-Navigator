"""Free-API sources behind the Source protocol.

Each source sends the date window to its API, but the layer in timesplit.py
never trusts that and re-checks every date. All dates here are returned as raw
strings (normalised to YYYY-MM-DD only when the API gave a full date), so a
year-only or missing date reaches the layer and is dropped there.
"""
import logging
import os
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Protocol

import httpx
from pydantic import BaseModel

USER_AGENT = "research-navigator-study/0.1 (academic literature search client)"


_KEY_PARAM = re.compile(r"(api_key=)[^&\s'\")]+", re.I)
_SECRET_ENV = ("OPENALEX_API_KEY",)
_REGISTERED: set[str] = set()  # key values passed as arguments (env unset): replaced literally too


def redact(text: str) -> str:
    """Strip API keys from any text that may be logged or stored: the api_key= URL parameter (OpenAlex accepts the
    key only there) and the literal value of every secret env var, wherever it appears."""
    text = _KEY_PARAM.sub(r"\1REDACTED", text)
    for v in (*(os.environ.get(n) for n in _SECRET_ENV), *_REGISTERED):
        if v:
            text = text.replace(v, "REDACTED")
    return text


# Redact at record creation: a logger filter does not run for child loggers (httpcore.http11 ...), a factory does.
_make_record = logging.getLogRecordFactory()


def _redacting_factory(*a, **kw):
    """Never raises. Redacts the RENDERED text; only if that changes it are msg/args replaced by the redacted string,
    otherwise the record is left exactly as logged (non-str msg and lazy args render as before)."""
    r = _make_record(*a, **kw)
    try:
        text = str(r.msg) % r.args if r.args else str(r.msg)
        if (clean := redact(text)) != text:
            r.msg, r.args = clean, None
    except Exception:  # noqa: BLE001  malformed call: logging reports it via handleError; show only redacted text
        try:
            r.msg = redact(str(r.msg))
            if isinstance(r.args, dict):
                r.args = {k: redact(str(v)) for k, v in r.args.items()}
            elif r.args:
                r.args = tuple(redact(str(x)) for x in r.args)
        except Exception:  # noqa: BLE001
            r.msg, r.args = "<unredactable log record>", None
    return r


logging.setLogRecordFactory(_redacting_factory)


class RawPaper(BaseModel):
    id: str
    title: str
    abstract: str = ""
    published: str | None = None
    source: str
    doi: str | None = None


@dataclass(frozen=True)
class Window:
    """lt: published < lt. ge: published >= ge. le: published <= le."""
    lt: date | None = None
    ge: date | None = None
    le: date | None = None

    def key(self) -> str:
        parts = [f"{k}:{v.isoformat()}" for k, v in (("lt", self.lt), ("ge", self.ge), ("le", self.le)) if v]
        return ",".join(parts)

    def contains(self, d: date) -> bool:
        return (self.lt is None or d < self.lt) and (self.ge is None or d >= self.ge) \
            and (self.le is None or d <= self.le)

    def bounds(self) -> tuple[date | None, date | None]:
        """Inclusive (start, end) dates to send to an API."""
        ends = [x for x in (self.lt and self.lt - timedelta(days=1), self.le) if x]
        return self.ge, (min(ends) if ends else None)


class ForbiddenInAgent(RuntimeError):
    pass


# Set by PastSearch: the cutoff T of this process. In agent mode no request may reach past it.
_CUTOFF: date | None = None


def set_cutoff(T: date) -> None:
    """Monotonic non-increasing: a later T is ignored, so agent code cannot widen the guard."""
    global _CUTOFF
    if _CUTOFF is not None and T > _CUTOFF:
        logging.getLogger(__name__).warning("ignored attempt to raise cutoff from %s to %s", _CUTOFF, T)
        return
    _CUTOFF = T


def _reset_cutoff_for_tests() -> None:
    """TEST ONLY: the single way to raise or clear the cutoff."""
    global _CUTOFF
    _CUTOFF = None


def in_agent() -> bool:
    return os.environ.get("NAVIGATOR_AGENT", "").strip().lower() in ("1", "true", "yes")


def check_window(window: "Window") -> None:
    """Single choke point: with the agent flag set, only a pure past window (lt <= T) may be requested."""
    if in_agent() and not (window.lt is not None and window.ge is None and window.le is None
                           and _CUTOFF is not None and window.lt <= _CUTOFF):
        raise ForbiddenInAgent(f"window {window.key() or 'unbounded'} is not strictly before T in the agent process")


class Source(Protocol):
    name: str

    def search(self, query: str, limit: int, window: Window) -> list[RawPaper]: ...


class RateLimiter:
    def __init__(self, min_interval: float, *, now=time.monotonic, sleep=time.sleep):
        self.min_interval, self._last, self._lock = min_interval, None, threading.Lock()
        self._now, self._sleep = now, sleep

    def wait(self) -> None:
        with self._lock:
            if self._last is not None and (d := self._last + self.min_interval - self._now()) > 0:
                self._sleep(d)
            self._last = self._now()


_SHARED: dict[tuple[str, bool], RateLimiter] = {}
_SHARED_LOCK = threading.Lock()


def shared_limiter(kind: str, keyed: bool, interval: float) -> RateLimiter:
    """One process-wide limiter per (source kind, key presence): the key's quota is cumulative across every
    instance (guard, future pool, key papers ...), so per-instance limiters add up past the limit (E-L6)."""
    with _SHARED_LOCK:
        return _SHARED.setdefault((kind, keyed), RateLimiter(interval))


# Semantic Scholar throttles about 40 percent of keyed requests whatever the pacing (D-T28), so it retries patiently.
S2_ATTEMPTS = 8
S2_WAIT_CAP = 30.0  # seconds: cap for the backoff (2, 4, 8, 16, 30 ...) and for Retry-After
S2_JITTER = 0.2


def _get(url: str, params: dict, limiter: RateLimiter, headers: dict | None = None, *,
         sleep=time.sleep, http_get=httpx.get, patient: bool = False, rand=random.random) -> httpx.Response:
    """GET on 429/5xx with backoff and Retry-After honoured. Default: up to 4 attempts, waits 1, 2, 4 s, total wait
    <= 60 s. patient (Semantic Scholar): S2_ATTEMPTS attempts, waits 2, 4, 8, 16, 30 ... capped at S2_WAIT_CAP
    (Retry-After too) with +/-S2_JITTER jitter, no total cap. The limiter is applied before every attempt, retries included."""
    attempts, cap = (S2_ATTEMPTS, S2_WAIT_CAP) if patient else (4, 60.0)
    waited = 0.0
    for attempt in range(attempts):
        limiter.wait()
        try:
            r = http_get(url, params=params, headers={"User-Agent": USER_AGENT, **(headers or {})},
                         timeout=30, follow_redirects=True)
        except httpx.HTTPError as e:  # its message can carry the URL, key included
            raise type(e)(redact(str(e))) from None
        if r.status_code != 429 and r.status_code < 500:
            break
        if attempt == attempts - 1:
            break
        ra = r.headers.get("Retry-After", "")
        ra_s = float(ra) if ra.replace(".", "", 1).isdigit() else None
        if patient:
            delay = max(1.0, min(ra_s, cap)) if ra_s is not None else min(2.0 ** (attempt + 1), cap) * (1 + S2_JITTER * (2 * rand() - 1))
        else:  # exactly the pre-Task-28 policy: 1, 2, 4 s, Retry-After honoured, total wait <= 60 s
            delay = min(ra_s if ra_s is not None else 2.0 ** attempt, 60 - waited)
        if delay <= 0:
            break
        sleep(delay)
        waited += delay
    try:
        r.raise_for_status()
    except httpx.HTTPStatusError as e:  # "... for url '<url>'" would carry the key
        raise httpx.HTTPStatusError(redact(str(e)), request=e.request, response=e.response) from None
    return r


S2_BREAKER_OPEN_AFTER = 3  # consecutive queries that exhausted all attempts
S2_BREAKER_COOLDOWN = 120.0  # seconds before one probe query may try again


class S2Unavailable(httpx.HTTPStatusError):
    """Raised at once while the Semantic Scholar breaker is open. Still an HTTPStatusError, so callers fail closed."""


class S2Breaker:
    """Process-wide consecutive-failure breaker: an outage must not cost every query the full ~144 s of retries."""

    def __init__(self, now=time.monotonic):
        self._now, self.fails, self.opened_at, self._last, self._lock = now, 0, None, None, threading.Lock()

    def before(self) -> None:
        with self._lock:
            if self.opened_at is not None and self._now() - self.opened_at < S2_BREAKER_COOLDOWN and self._last:
                e = self._last
                raise S2Unavailable(f"Semantic Scholar unavailable: {self.fails} consecutive queries exhausted their "
                                    "retries", request=e.request, response=e.response)

    def after(self, err: httpx.HTTPStatusError | None) -> None:
        with self._lock:
            if err is None:
                self.fails, self.opened_at = 0, None
            elif err.response.status_code == 429 or err.response.status_code >= 500:  # an exhausted retry loop
                self.fails, self._last = self.fails + 1, err
                if self.fails >= S2_BREAKER_OPEN_AFTER:  # also re-opens after a failed probe
                    self.opened_at = self._now()


_S2_BREAKER = S2Breaker()


def _full_date(s: str | None) -> str | None:
    """Keep only a full YYYY-MM-DD (strip a time part); anything else passes through unchanged."""
    return s[:10] if s and len(s) > 10 and s[10] in "T " else s


_ATOM = "{http://www.w3.org/2005/Atom}"


def parse_arxiv(xml_text: str) -> list[RawPaper]:
    out = []
    for e in ET.fromstring(xml_text).iter(_ATOM + "entry"):
        aid = e.findtext(_ATOM + "id", "").rsplit("/abs/", 1)[-1]
        aid = aid.rsplit("v", 1)[0] if "v" in aid else aid
        # <published> is the v1 submission date; <updated> is the latest version and is ignored
        out.append(RawPaper(id=f"arxiv:{aid}", title=" ".join(e.findtext(_ATOM + "title", "").split()),
                            abstract=" ".join(e.findtext(_ATOM + "summary", "").split()),
                            published=_full_date(e.findtext(_ATOM + "published")), source="arxiv"))
    return out


class ArxivSource:
    name = "arxiv"

    def __init__(self):
        self.limiter = RateLimiter(3.0)

    def search(self, query, limit, window):
        check_window(window)
        start, end = window.bounds()
        q = f'all:"{query}"'
        if start or end:  # submittedDate is the v1 date
            lo = start.strftime("%Y%m%d") + "0000" if start else "199101010000"
            hi = end.strftime("%Y%m%d") + "2359" if end else "209912312359"
            q += f" AND submittedDate:[{lo} TO {hi}]"
        r = _get("https://export.arxiv.org/api/query",
                 {"search_query": q, "max_results": limit, "sortBy": "relevance"}, self.limiter)
        return parse_arxiv(r.text)


def parse_openalex(data: dict) -> list[RawPaper]:
    out = []
    for w in data.get("results", []):
        idx = w.get("abstract_inverted_index") or {}
        words = sorted((pos, word) for word, poss in idx.items() for pos in poss)
        out.append(RawPaper(id=w["id"], title=w.get("title") or "", abstract=" ".join(x for _, x in words),
                            published=w.get("publication_date"), source="openalex", doi=w.get("doi")))
    return out


class OpenAlexSource:
    name = "openalex"

    def __init__(self, api_key: str | None = None):
        # explicit argument wins; unset or empty env = keyless, exactly as before. Never stored in cache keys or logs.
        self.key = (api_key if api_key is not None else os.environ.get("OPENALEX_API_KEY")) or None
        if self.key and len(self.key) >= 12:  # shorter strings are not real keys and would corrupt unrelated text
            _REGISTERED.add(self.key)
        self.limiter = RateLimiter(0.2)

    def __repr__(self):
        return f"OpenAlexSource(keyed={bool(self.key)})"

    def search(self, query, limit, window):
        check_window(window)
        start, end = window.bounds()
        flt = ",".join(f"{k}:{v.isoformat()}" for k, v in
                       (("from_publication_date", start), ("to_publication_date", end)) if v)
        params = {"search": query, "per-page": min(limit, 200)}
        if flt:
            params["filter"] = flt
        if self.key:  # docs.openalex.org documents only the api_key query parameter, so the URL carries it: see redact()
            params["api_key"] = self.key
        return parse_openalex(_get("https://api.openalex.org/works", params, self.limiter).json())


def parse_s2(data: dict) -> list[RawPaper]:
    return [RawPaper(id=f"s2:{p['paperId']}", title=p.get("title") or "", abstract=p.get("abstract") or "",
                     published=p.get("publicationDate"), source="semanticscholar",
                     doi=(p.get("externalIds") or {}).get("DOI")) for p in data.get("data") or []]


class SemanticScholarSource:
    name = "semanticscholar"

    def __init__(self):
        self.key = os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
        if self.key and len(self.key) >= 12:  # same rule as OpenAlex: x-api-key must never reach a log or exception
            _REGISTERED.add(self.key)
        # 1.5 s keyed (quota is 1 req/s cumulative, margin for start-to-start jitter); keyless pool is shared and slow
        self.limiter = shared_limiter("semanticscholar", bool(self.key), 1.5 if self.key else 5.0)

    def __repr__(self) -> str:
        return f"SemanticScholarSource(keyed={bool(self.key)})"

    def search(self, query, limit, window):
        check_window(window)
        start, end = window.bounds()
        params = {"query": query, "limit": min(limit, 100), "fields": "title,abstract,publicationDate,externalIds"}
        if start or end:
            params["publicationDateOrYear"] = f"{start.isoformat() if start else ''}:{end.isoformat() if end else ''}"
        h = {"x-api-key": self.key} if self.key else None
        _S2_BREAKER.before()
        try:
            r = _get("https://api.semanticscholar.org/graph/v1/paper/search", params, self.limiter, h, patient=True)
        except httpx.HTTPStatusError as e:
            _S2_BREAKER.after(e)
            raise
        _S2_BREAKER.after(None)
        return parse_s2(r.json())


DEFAULT_SOURCES = ("openalex", "arxiv")


def parse_sources(raw: str | None) -> tuple[str, ...]:
    """NAVIGATOR_SEARCH_SOURCES: None (unset) = the default pair; otherwise a non-empty comma list of known names.
    Fails closed (ValueError) on an unknown name, an empty item or an empty list; duplicates collapse, order kept."""
    if raw is None:
        return DEFAULT_SOURCES
    names = [n.strip().lower() for n in raw.split(",")]
    if not raw.strip() or any(n not in DEFAULT_SOURCES for n in names):
        raise ValueError(f"bad search sources {raw!r}: use a comma list from {', '.join(DEFAULT_SOURCES)}")
    return tuple(dict.fromkeys(names))
