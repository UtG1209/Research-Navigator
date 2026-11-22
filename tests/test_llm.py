import pytest

from navigator.config.loader import ModelSpec
from navigator.llm import LLM, BudgetExceeded, RateLimited

SPEC = ModelSpec(provider="groq", model="m", training_cutoff="2024-06-01",
                 input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)


class Fake:
    def __init__(self, fail_429=0):
        self.calls = 0
        self.fail_429 = fail_429

    def __call__(self, spec, system, user, seed):
        self.calls += 1
        if self.calls <= self.fail_429:
            raise RateLimited()
        return "out", 1_000_000, 500_000


def mk(t, budget=100.0, **kw):
    return LLM(SPEC, budget_usd=budget, transport=t, sleep=lambda s: None, **kw)


def test_cost_computed():
    t = Fake()
    c = mk(t).complete("s", "u", tag="x")
    assert (c.text, c.cost_usd, t.calls) == ("out", 2.0, 1)


def test_cache_hit_makes_zero_transport_calls():
    t = Fake()
    llm = mk(t)
    a = llm.complete("s", "u", tag="x")
    b = llm.complete("s", "u", tag="x")
    assert t.calls == 1 and b.text == a.text and b.cost_usd == 0.0
    assert llm.spent == 2.0


def test_use_cache_false_always_calls_transport():
    t = Fake()
    llm = mk(t)
    for _ in range(3):
        llm.complete("s", "u", tag="x", use_cache=False)
    assert t.calls == 3


def test_seed_is_part_of_cache_key():
    t = Fake()
    llm = mk(t)
    llm.complete("s", "u", tag="x", seed=1)
    llm.complete("s", "u", tag="x", seed=2)
    assert t.calls == 2


def test_budget_exceeded_raises():
    t = Fake()
    llm = mk(t, budget=2.0)
    llm.complete("s", "u1", tag="x")  # spends 2.0, at cap
    with pytest.raises(BudgetExceeded):
        llm.complete("s", "u2", tag="x")
    assert t.calls == 1


def test_retries_429_then_succeeds():
    t = Fake(fail_429=2)
    assert mk(t).complete("s", "u", tag="x").text == "out"
    assert t.calls == 3


def test_gives_up_after_max_retries():
    t = Fake(fail_429=99)
    with pytest.raises(RateLimited):
        mk(t, max_retries=3).complete("s", "u", tag="x")
    assert t.calls == 4


def test_on_call_hook_sees_every_call():
    seen = []
    t = Fake()
    llm = mk(t, on_call=lambda tag, c, cached: seen.append((tag, cached)))
    llm.complete("s", "u", tag="a")
    llm.complete("s", "u", tag="a")
    assert seen == [("a", False), ("a", True)]
