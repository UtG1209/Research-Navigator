import logging
from datetime import date, timedelta

import pytest

from navigator.loop.trace import Tracer, load_trace
from navigator.scoring.future_pool import ForbiddenInAgent, FuturePool
from navigator.search import sources as sources_mod
from navigator.search.cache import SearchCache
from navigator.search.sources import ArxivSource, RawPaper, Window, _get, parse_arxiv
from navigator.search.timesplit import PastSearch, fetch, key_terms
from navigator.types import Paper

T = date(2025, 8, 1)
SCORING = date(2026, 11, 1)


class FakeSource:
    """Ignores the date window on purpose: the layer must re-check."""
    name = "fake"

    def __init__(self, items, paged=False, honest=False, name="fake"):
        self.items, self.paged, self.honest, self.name = items, paged, honest, name
        self.calls, self.queries = 0, []

    def search(self, query, limit, window):
        self.calls += 1
        items = list(self.items)
        if self.honest:  # an API that does honour the window
            items = [r for r in items if r.published and window.contains(date.fromisoformat(r.published))]
        if self.paged:  # each distinct query yields the next slice, so queries find distinct papers
            if query not in self.queries:
                self.queries.append(query)
            k = self.queries.index(query)
            return items[k * limit:(k + 1) * limit]
        return items[:limit]


def raw(i, published, title=None):
    return RawPaper(id=f"p{i}", title=title or f"title {i}", abstract="abs", published=published, source="fake")


def past(src, tmp_path, **kw):
    return PastSearch([src], T, SearchCache(tmp_path / "c.db"), **kw)


def test_past_search_drops_papers_on_or_after_T(tmp_path):
    src = FakeSource([raw(1, "2025-07-31"), raw(2, "2025-08-02"), raw(3, "2026-01-01")])
    assert [p.id for p in past(src, tmp_path).search("q")] == ["p1"]


def test_paper_dated_exactly_T_excluded_from_past_included_in_future(tmp_path):
    src = FakeSource([raw(1, "2025-08-01")])
    assert past(src, tmp_path).search("q") == []
    pool = FuturePool([src], T, SCORING, SearchCache(tmp_path / "f.db"))
    assert [p.id for p in pool.build("topic", [])] == ["p1"]


def test_future_pool_window_upper_bound_inclusive(tmp_path):
    src = FakeSource([raw(1, "2026-11-01"), raw(2, "2026-11-02"), raw(3, "2025-07-31")])
    pool = FuturePool([src], T, SCORING, SearchCache(tmp_path / "f.db"))
    assert [p.id for p in pool.build("topic", [])] == ["p1"]


@pytest.mark.parametrize("bad", ["2024", "2024-05", None, "yesterday", "2024-13-45", ""])
def test_bad_dates_dropped_and_logged(tmp_path, caplog, bad):
    src = FakeSource([raw(1, bad), raw(2, "2024-01-01")])
    with caplog.at_level(logging.WARNING):
        out = past(src, tmp_path).search("q")
    assert [p.id for p in out] == ["p2"]
    assert any("p1" in r.getMessage() for r in caplog.records)


def test_year_only_date_dropped_and_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert past(FakeSource([raw(1, "2024")]), tmp_path).search("q") == []
    assert any("p1" in r.getMessage() and "date" in r.getMessage() for r in caplog.records)


def test_missing_date_dropped_and_logged(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        assert past(FakeSource([raw(1, None)]), tmp_path).search("q") == []
    assert any("p1" in r.getMessage() for r in caplog.records)


ATOM = """<feed xmlns="http://www.w3.org/2005/Atom"><entry>
<id>http://arxiv.org/abs/2401.00001v3</id><published>2025-07-20T10:00:00Z</published>
<updated>2025-09-15T10:00:00Z</updated><title>A  Title</title><summary>Abs</summary></entry></feed>"""


def test_arxiv_revised_after_T_uses_v1_date(tmp_path):
    (p,) = parse_arxiv(ATOM)
    assert p.published == "2025-07-20" and p.id == "arxiv:2401.00001"
    assert [x.id for x in past(FakeSource([p]), tmp_path).search("q")] == ["arxiv:2401.00001"]


def test_cache_second_call_zero_network_calls(tmp_path):
    src = FakeSource([raw(1, "2024-01-01")])
    ps = past(src, tmp_path)
    ps.search("q")
    assert src.calls == 1
    assert [p.id for p in ps.search("q")] == ["p1"]
    assert src.calls == 1
    # a fresh object on the same db file still hits
    assert [p.id for p in past(src, tmp_path).search("q")] == ["p1"]
    assert src.calls == 1


def test_cache_hit_still_rechecks_dates(tmp_path):
    src = FakeSource([raw(1, "2024-01-01")])
    cache = SearchCache(tmp_path / "c.db")
    PastSearch([src], T, cache).search("q")
    # a later, earlier-cutoff search must not reuse a different window's entry
    PastSearch([src], date(2023, 1, 1), cache, window_lt=date(2023, 1, 1)).search("q")
    assert src.calls == 2


def test_future_pool_raises_when_agent_flag_set(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    src = FakeSource([raw(1, "2026-01-01")])
    pool = FuturePool([src], T, SCORING, SearchCache(tmp_path / "f.db"))
    with pytest.raises(ForbiddenInAgent):
        pool.build("topic", [])
    assert src.calls == 0


def test_future_pool_capped_at_500(tmp_path):
    day = date(2025, 9, 1)
    src = FakeSource([raw(i, (day + timedelta(days=i % 300)).isoformat()) for i in range(700)], paged=True)
    pool = FuturePool([src], T, SCORING, SearchCache(tmp_path / "f.db"))
    assert len(pool.build("topic", ["a", "b", "c", "d", "e", "f"])) == 500


def test_past_search_refuses_window_not_before_T(tmp_path):
    with pytest.raises(ValueError):
        past(FakeSource([]), tmp_path, window_lt=T + timedelta(days=1))
    past(FakeSource([]), tmp_path, window_lt=T)  # published < T is the correct past window


def test_key_terms_basic():
    papers = [Paper(id="1", title="Graph neural networks", abstract="The graph neural networks are used for molecules.",
                    published=date(2024, 1, 1), source="x")]
    terms = key_terms(papers, n=5)
    assert "graph" in terms and "neural" in terms and "graph neural" in terms
    assert "the" not in terms and len(terms) <= 5


def test_search_emits_trace(tmp_path):
    src = FakeSource([raw(1, "2024-01-01"), raw(2, "2025-09-01")])
    ps = past(src, tmp_path)
    tr = Tracer(tmp_path / "run")
    with tr.active():
        ps.search("q", stage=4)
        ps.search("q", stage=4)
    tr.record(4, {}, {}, [], 0.0)
    calls = load_trace(tmp_path / "run")[0].tool_calls
    assert calls[0] == {"kind": "search", "query": "q", "n_results": 1, "cache_hit": False, "n_dropped_date": 1}
    assert calls[1]["cache_hit"] is True


def test_search_no_tracer_no_stage_ok(tmp_path):
    past(FakeSource([raw(1, "2024-01-01")]), tmp_path).search("q")


# ---- review fixes

def dup(i, published, src, doi="10.1/x", title="same paper"):
    return RawPaper(id=f"{src}{i}", title=title, abstract="a", published=published, source=src, doi=doi)


def test_dedup_keeps_earliest_date_across_sources(tmp_path):
    a = FakeSource([dup(1, "2024-06-01", "a")], name="a")
    b = FakeSource([dup(2, "2024-01-01", "b", doi="HTTPS://doi.org/10.1/X")], name="b")
    out = PastSearch([a, b], T, SearchCache(tmp_path / "c.db")).search("q")
    assert len(out) == 1 and out[0].published == date(2024, 1, 1)


def test_dedup_happens_before_window_filter(tmp_path):
    a = FakeSource([dup(1, "2025-07-01", "a")], name="a")  # pre-T copy
    b = FakeSource([dup(2, "2025-09-01", "b")], name="b")  # later copy
    papers, _, _ = fetch([a, b], SearchCache(tmp_path / "c.db"), "q", 20, Window(ge=T, le=SCORING))
    assert papers == []


def test_future_pool_excludes_paper_with_pre_T_copy(tmp_path):
    a = FakeSource([dup(1, "2025-06-01", "a"), dup(3, "2025-09-05", "a", doi="10.1/y", title="other")],
                   honest=True, name="a")
    b = FakeSource([dup(2, "2025-09-01", "b")], honest=True, name="b")
    out = FuturePool([a, b], T, SCORING, SearchCache(tmp_path / "f.db")).build("topic", [])
    assert [p.title for p in out] == ["other"]


def test_guard_blocks_fetch_with_future_window_when_agent_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    monkeypatch.setattr(sources_mod, "_CUTOFF", T)
    src = FakeSource([raw(1, "2026-01-01")])
    for w in (Window(ge=T, le=SCORING), Window(lt=T + timedelta(days=1)), Window()):
        with pytest.raises(ForbiddenInAgent):
            fetch([src], SearchCache(tmp_path / "c.db"), "q", 5, w)
    assert src.calls == 0


def test_guard_blocks_source_search_with_future_window_when_agent_flag(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    monkeypatch.setattr(sources_mod, "_CUTOFF", T)
    monkeypatch.setattr(sources_mod.httpx, "get", lambda *a, **k: pytest.fail("network call"))
    for s in (ArxivSource(), sources_mod.OpenAlexSource(), sources_mod.SemanticScholarSource()):
        with pytest.raises(ForbiddenInAgent):
            s.search("q", 5, Window(ge=T, le=SCORING))


@pytest.mark.parametrize("v", ["1", "true", "TRUE", "Yes", " yes "])
def test_guard_accepts_truthy_variants(monkeypatch, v):
    monkeypatch.setenv("NAVIGATOR_AGENT", v)
    monkeypatch.setattr(sources_mod, "_CUTOFF", T)
    with pytest.raises(ForbiddenInAgent):
        sources_mod.check_window(Window(ge=T))


def test_guard_does_not_block_past_search_when_flag_set(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    src = FakeSource([raw(1, "2024-01-01")])
    assert [p.id for p in past(src, tmp_path).search("q")] == ["p1"]


class Resp:
    def __init__(self, status, headers=None):
        self.status_code, self.headers = status, headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http {self.status_code}")


def run_get(statuses):
    seq, sleeps, calls = list(statuses), [], []

    def http_get(*a, **k):
        calls.append(1)
        return seq.pop(0)

    lim = sources_mod.RateLimiter(0)
    return lambda: _get("u", {}, lim, sleep=sleeps.append, http_get=http_get), sleeps, calls


def test_retry_on_429_then_success():
    go, sleeps, calls = run_get([Resp(429), Resp(503), Resp(200)])
    assert go().status_code == 200 and len(calls) == 3 and sleeps == [2.0, 4.0]


def test_retry_gives_up_after_max_attempts_and_raises():
    go, sleeps, calls = run_get([Resp(500)] * 6)
    with pytest.raises(RuntimeError):
        go()
    assert len(calls) == 4 and len(sleeps) == 3


def test_retry_honors_retry_after_without_real_sleep():
    go, sleeps, _ = run_get([Resp(429, {"Retry-After": "7"}), Resp(429, {"Retry-After": "500"}), Resp(200)])
    assert go().status_code == 200 and sleeps == [7.0, 30.0]  # Retry-After capped at 30 s


def test_limit_interleaves_sources(tmp_path):
    a = FakeSource([raw(i, "2024-01-01", title=f"a {i}") for i in range(5)], name="a")
    b = FakeSource([raw(10 + i, "2024-01-01", title=f"b {i}") for i in range(5)], name="b")
    out = PastSearch([a, b], T, SearchCache(tmp_path / "c.db")).search("q", limit=4)
    assert [p.id for p in out] == ["p0", "p10", "p1", "p11"]


def test_cache_hit_drops_planted_out_of_window_row(tmp_path):
    cache = SearchCache(tmp_path / "c.db")
    ps = PastSearch([FakeSource([])], T, cache)
    cache.put("fake", "q", ps.window.key(), 20, [raw(1, "2026-01-01").model_dump(), raw(2, "2024-01-01").model_dump()])
    assert [p.id for p in ps.search("q")] == ["p2"]
    assert ps.sources[0].calls == 0


# ---- cutoff monotonicity and fail-closed

def test_set_cutoff_cannot_be_widened_by_later_pastsearch(tmp_path, monkeypatch):
    past(FakeSource([]), tmp_path)  # registers T
    PastSearch([FakeSource([])], T + timedelta(days=400), SearchCache(tmp_path / "x.db"))
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        sources_mod.check_window(Window(lt=T + timedelta(days=400)))
    sources_mod.check_window(Window(lt=T))


def test_set_cutoff_can_be_narrowed(tmp_path, monkeypatch):
    past(FakeSource([]), tmp_path)
    PastSearch([FakeSource([])], date(2024, 1, 1), SearchCache(tmp_path / "x.db"))
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        sources_mod.check_window(Window(lt=T))
    sources_mod.check_window(Window(lt=date(2024, 1, 1)))


def test_fail_closed_when_flag_set_and_no_cutoff_registered(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        sources_mod.check_window(Window(lt=date(2000, 1, 1)))


def test_cutoff_state_does_not_leak_between_tests_a(tmp_path):
    past(FakeSource([]), tmp_path)
    assert sources_mod._CUTOFF == T


def test_cutoff_state_does_not_leak_between_tests_b():
    import os
    assert sources_mod._CUTOFF is None and "NAVIGATOR_AGENT" not in os.environ
