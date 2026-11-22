import pytest

from navigator.config.loader import ModelSpec
from navigator.llm import LLM, RateLimited
from navigator.ratelimit import RateLimiter
from tests.test_llm import SPEC, Fake, tr


class Clock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps: list[float] = []

    def now(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def lim(clock, tpm=None, tpd=None, rpm=None):
    return RateLimiter(tpm, tpd, rpm, now=clock.now, sleep=clock.sleep)


def test_ratelimit_blocks_when_tpm_exceeded():
    c = Clock()
    r = lim(c, tpm=100)
    r.acquire(60)
    r.record(60)
    c.t += 10
    r.acquire(50)
    assert c.sleeps == [50.0]  # first call leaves the minute window at t=1060


def test_ratelimit_releases_after_window_slides():
    c = Clock()
    r = lim(c, tpm=100)
    r.acquire(60)
    r.record(60)
    c.t += 61
    r.acquire(50)
    assert c.sleeps == []


def test_ratelimit_daily_cap_blocks_until_next_day_window():
    c = Clock()
    r = lim(c, tpd=100)
    r.acquire(80)
    r.record(80)
    c.t += 3600
    r.acquire(30)
    assert c.sleeps == [86400.0 - 3600]


def test_ratelimit_none_limits_never_sleep():
    c = Clock()
    r = lim(c)
    for _ in range(1000):
        r.acquire(10**6)
        r.record(10**6)
    assert c.sleeps == []


def test_ratelimit_rpm_blocks_third_request():
    c = Clock()
    r = lim(c, rpm=2)
    for _ in range(3):
        r.acquire(1)
        r.record(1)
    assert c.sleeps == [60.0]


def test_ratelimit_record_replaces_estimate():
    c = Clock()
    r = lim(c, tpm=100)
    r.acquire(10)
    r.record(90)  # actual usage was far above the estimate
    r.acquire(20)
    assert c.sleeps == [60.0]


def test_ratelimit_estimate_above_limit_waits_for_empty_window():
    c = Clock()
    r = lim(c, tpm=100)
    r.acquire(10)
    r.record(10)
    r.acquire(500)  # clamped to the limit, so it fits once the window is empty
    assert c.sleeps == [60.0]


def test_from_spec_reads_config_limits():
    spec = ModelSpec(provider="groq", model="m", training_cutoff="2024-06-01", tpm=8000, tpd=200000, rpm=30)
    r = RateLimiter.from_spec(spec)
    assert (r.tpm, r.tpd, r.rpm) == (8000, 200000, 30)
    assert RateLimiter.from_spec(SPEC) is None  # no limits configured


class FakeLimiter:
    def __init__(self):
        self.calls = []

    def acquire(self, n, max_wait=None):
        self.calls.append(("acquire", n))

    def record(self, n):
        self.calls.append(("record", n))


def test_llm_cache_hit_does_not_touch_limiter():
    t, fl = Fake(), FakeLimiter()
    llm = LLM(SPEC, tracker=tr(), transport=t, sleep=lambda s: None, limiter=fl)
    llm.complete("s", "u", tag="x")
    llm.complete("s", "u", tag="x")
    assert t.calls == 1 and [k for k, _ in fl.calls] == ["acquire", "record"]


def test_llm_real_call_acquires_then_records():
    t, fl = Fake(), FakeLimiter()
    LLM(SPEC, tracker=tr(), transport=t, sleep=lambda s: None, limiter=fl).complete("sys", "user", tag="x")
    assert fl.calls[0][0] == "acquire" and fl.calls[0][1] > 0
    assert fl.calls[1] == ("record", 1_500_000)


def test_llm_429_attempt_records_zero_and_reacquires():
    t, fl = Fake(fail_429=1), FakeLimiter()
    LLM(SPEC, tracker=tr(), transport=t, sleep=lambda s: None, limiter=fl).complete("s", "u", tag="x")
    assert [k for k, _ in fl.calls] == ["acquire", "record", "acquire", "record"]
    assert fl.calls[1] == ("record", 0) and fl.calls[3] == ("record", 1_500_000)
    assert isinstance(RateLimited(), RuntimeError)


def test_acquire_raises_wait_too_long_beyond_max_wait():
    from navigator.ratelimit import WaitTooLong
    c = Clock()
    r = lim(c, tpd=100)
    r.acquire(100)
    r.record(100)
    with pytest.raises(WaitTooLong) as e:
        r.acquire(10, max_wait=300)
    assert e.value.wait_s == pytest.approx(86400.0) and c.sleeps == []
    c.t += 200
    r2 = lim(c, tpm=100)
    r2.acquire(100)
    r2.record(100)
    r2.acquire(10, max_wait=300)  # a wait under the maximum still blocks normally
    assert c.sleeps == [60.0]
