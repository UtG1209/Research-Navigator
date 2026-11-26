"""Task 28: shared Semantic Scholar limiter, Retry-After, key redaction, ARC image id retry (E-L6, E-L8)."""
import logging
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from navigator.isolation.container import ImageUnavailable, arc_image_id
from navigator.search import sources
from navigator.search.sources import RateLimiter, SemanticScholarSource, Window, _get

S = "SENTINEL-s2-key-0123456789"
WIN = Window(lt=date(2025, 8, 1))


class Clock:
    def __init__(self):
        self.t, self.sleeps = 100.0, []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def resp(status, headers=None):
    return httpx.Response(status, json={"data": []}, headers=headers or {}, request=httpx.Request("GET", "https://x/y"))


def seq(*statuses):
    calls = []

    def g(url, **kw):
        calls.append(kw)
        st = statuses[min(len(calls) - 1, len(statuses) - 1)]
        return resp(*st) if isinstance(st, tuple) else resp(st)
    return g, calls


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(sources, "_SHARED", {})
    monkeypatch.setenv("SEMANTIC_SCHOLAR_API_KEY", S)


def test_instances_share_one_limiter_and_it_spaces_requests():
    a, b = SemanticScholarSource(), SemanticScholarSource()
    assert a.limiter is b.limiter and a.limiter.min_interval == 1.5
    c = Clock()
    a.limiter._now, a.limiter._sleep = c.now, c.sleep
    for src in (a, b, a, b):
        src.limiter.wait()
    assert c.sleeps == [1.5, 1.5, 1.5]


def test_keyed_and_keyless_do_not_share(monkeypatch):
    keyed = SemanticScholarSource().limiter
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY")
    keyless = SemanticScholarSource().limiter
    assert keyed is not keyless and keyless.min_interval == 5.0


def test_retry_after_honoured_and_capped():
    sl = []
    g, calls = seq((429, {"Retry-After": "7"}), (429, {"Retry-After": "500"}), 200)
    r = _get("https://x/y", {}, RateLimiter(0), sleep=sl.append, http_get=g)
    assert r.status_code == 200 and len(calls) == 3 and sl == [7.0, 30.0]


def test_backoff_starts_at_2s_and_429_then_success():
    sl = []
    g, calls = seq(429, 429, 200)
    assert _get("https://x/y", {}, RateLimiter(0), sleep=sl.append, http_get=g).status_code == 200
    assert sl == [2.0, 4.0]


def test_exhausted_retries_still_raise():
    g, calls = seq(429)
    with pytest.raises(httpx.HTTPStatusError):
        _get("https://x/y", {}, RateLimiter(0), sleep=lambda s: None, http_get=g)
    assert len(calls) == 4


@pytest.mark.parametrize("status", [200, 429])
def test_key_never_in_logs_exceptions_or_repr(monkeypatch, caplog, status):
    caplog.set_level(logging.DEBUG)
    src = SemanticScholarSource()
    g, calls = seq(status)

    def logged(url, headers=None, **kw):
        logging.getLogger("httpx").info("request headers %s", headers)
        return g(url, headers=headers, **kw)
    monkeypatch.setattr(sources, "_get", lambda *a, _g=sources._get, **k: _g(*a, sleep=lambda s: None, http_get=logged, **k))
    src.limiter = RateLimiter(0)
    try:
        src.search("q", 5, WIN)
    except Exception as e:  # noqa: BLE001
        assert S not in str(e) and S not in repr(e)
    assert calls and calls[0]["headers"]["x-api-key"] == S  # key was really sent
    assert S not in caplog.text and S not in repr(src)


def fake_docker(*outs):
    calls = []

    def d(*args):
        calls.append(args)
        rc, out = outs[min(len(calls) - 1, len(outs) - 1)]
        return SimpleNamespace(returncode=rc, stdout=out, stderr="No such image" if rc else "")
    return d, calls


def test_image_id_retries_inspect_then_succeeds():
    sl = []
    d, calls = fake_docker((1, ""), (1, ""), (0, "sha256:abc\n"))
    assert arc_image_id(d, sleep=sl.append) == "sha256:abc" and len(calls) == 3 and sl == [5.0, 5.0]


def test_image_id_falls_back_to_images_q():
    d, calls = fake_docker((1, ""), (1, ""), (1, ""), (0, "sha256:def\n"))
    assert arc_image_id(d, sleep=lambda s: None) == "sha256:def"
    assert calls[-1][0] == "images" and len(calls) == 4


def test_image_id_fails_closed_when_both_fail():
    d, calls = fake_docker((1, ""))
    with pytest.raises(ImageUnavailable):
        arc_image_id(d, sleep=lambda s: None)
    assert len(calls) == 4


def test_patient_always_failing_raises_after_exactly_8_attempts_with_bounded_wait():
    c = Clock()
    g, calls = seq(429)
    lim = RateLimiter(1.5, now=c.now, sleep=c.sleep)
    with pytest.raises(httpx.HTTPStatusError):
        _get("https://x/y", {}, lim, sleep=c.sleep, http_get=g, patient=True)
    assert len(calls) == sources.S2_ATTEMPTS == 8
    waits = c.t - 100.0
    assert 0.8 * 120 <= waits <= 1.2 * 120 + 8 * 1.5  # 2+4+8+16+30+30+30 with +/-20 percent, plus limiter slack


def test_patient_waits_are_capped_and_jittered(monkeypatch):
    sl = []
    g, _ = seq(429)
    with pytest.raises(httpx.HTTPStatusError):
        _get("https://x/y", {}, RateLimiter(0), sleep=sl.append, http_get=g, patient=True, rand=lambda: 1.0)
    assert sl == [2.4, 4.8, 9.6, 19.2, 36.0, 36.0, 36.0]  # +20 percent; the 30 s cap applies before jitter


def test_patient_limiter_applies_before_every_attempt_and_retry_after_capped():
    c = Clock()
    g, calls = seq((429, {"Retry-After": "500"}), 200)
    lim = RateLimiter(1.5, now=c.now, sleep=c.sleep)
    _get("https://x/y", {}, lim, sleep=lambda s: None, http_get=g, patient=True)
    assert len(calls) == 2 and c.sleeps == [1.5]  # second attempt went through the limiter (fake sleep adds no time)


def test_patient_all_succeed_with_40_percent_throttle_over_200_queries():
    import random
    rng = random.Random(7)  # jitter only
    c = Clock()
    lim = RateLimiter(1.5, now=c.now, sleep=c.sleep)
    n = [0]

    def g(url, **kw):
        n[0] += 1
        return resp(429 if n[0] % 5 in (1, 3) else 200)  # deterministic: 2 of every 5 requests throttled
    for _ in range(200):
        assert _get("https://x/y", {}, lim, sleep=c.sleep, http_get=g, patient=True,
                    rand=rng.random).status_code == 200
    assert n[0] > 200  # retries really happened


def test_default_policy_for_other_sources_is_still_4_attempts():
    g, calls = seq(500)
    with pytest.raises(httpx.HTTPStatusError):
        _get("https://x/y", {}, RateLimiter(0), sleep=lambda s: None, http_get=g)
    assert len(calls) == 4
