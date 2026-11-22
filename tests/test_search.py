import logging
from datetime import date, timedelta

import pytest

from navigator.loop.trace import Tracer, load_trace
from navigator.scoring.future_pool import ForbiddenInAgent, FuturePool
from navigator.search.cache import SearchCache
from navigator.search.sources import RawPaper, parse_arxiv
from navigator.search.timesplit import PastSearch, key_terms
from navigator.types import Paper

T = date(2025, 8, 1)
SCORING = date(2026, 11, 1)


class FakeSource:
    """Ignores the date window on purpose: the layer must re-check."""
    name = "fake"

    def __init__(self, items, paged=False):
        self.items, self.paged = items, paged
        self.calls = 0

    def search(self, query, limit, window):
        self.calls += 1
        if self.paged:  # each call yields the next slice, so distinct queries find distinct papers
            return list(self.items)[(self.calls - 1) * limit:self.calls * limit]
        return list(self.items)[:limit]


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
