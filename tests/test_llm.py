import pytest

from navigator.config.loader import Budgets, ModelSpec
from navigator.llm import LLM, BudgetExceeded, RateLimited, SpendTracker

SPEC = ModelSpec(provider="groq", model="m", training_cutoff="2024-06-01",
                 input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)


class Fake:
    def __init__(self, fail_429=0):
        self.calls = 0
        self.fail_429 = fail_429
        self.params = []

    def __call__(self, spec, system, user, seed, params):
        self.calls += 1
        self.params.append(params)
        if self.calls <= self.fail_429:
            raise RateLimited()
        return "out", 1_000_000, 500_000, "stop"


def tr(run=None, rnd=None, total=100.0):
    # unset lower scopes inherit the next scope up so the per_run <= per_round <= total rule holds
    rnd = total if rnd is None else rnd
    run = rnd if run is None else run
    return SpendTracker(Budgets(per_run_usd=run, per_round_usd=rnd, total_usd=total))


def mk(t, tracker=None, **kw):
    return LLM(SPEC, tracker=tracker or tr(), transport=t, sleep=lambda s: None, **kw)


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
    llm = mk(t, tr(total=2.0))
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


def test_per_run_cap_trips_with_scope_name():
    t = Fake()
    llm = mk(t, tr(run=2.0))
    llm.complete("s", "u1", tag="x")
    with pytest.raises(BudgetExceeded, match="per_run"):
        llm.complete("s", "u2", tag="x")
    assert t.calls == 1


def test_per_round_cap_trips():
    t = Fake()
    llm = mk(t, tr(rnd=2.0))
    llm.complete("s", "u1", tag="x")
    with pytest.raises(BudgetExceeded, match="per_round"):
        llm.complete("s", "u2", tag="x")
    assert t.calls == 1


def test_total_cap_trips_across_two_llm_instances_sharing_tracker():
    tracker = tr(total=2.0)
    t1, t2 = Fake(), Fake()
    mk(t1, tracker).complete("s", "u", tag="x")
    with pytest.raises(BudgetExceeded, match="total"):
        mk(t2, tracker).complete("s", "u2", tag="x")
    assert (t1.calls, t2.calls) == (1, 0) and tracker.total == 2.0


def test_new_round_resets_round_scope_only():
    t = Fake()
    tracker = tr(run=3.0, rnd=3.0, total=100.0)
    llm = mk(t, tracker)
    llm.complete("s", "u1", tag="x")
    tracker.new_round()
    assert (tracker.run, tracker.round, tracker.total) == (0.0, 0.0, 2.0)
    llm.complete("s", "u2", tag="x")
    assert tracker.total == 4.0 and t.calls == 2


def test_new_run_resets_run_scope_only():
    tracker = tr()
    llm = mk(Fake(), tracker)
    llm.complete("s", "u1", tag="x")
    tracker.new_run()
    assert (tracker.run, tracker.round, tracker.total) == (0.0, 2.0, 2.0)


def test_use_cache_false_does_not_write_cache():
    t = Fake()
    llm = mk(t)
    llm.complete("s", "u", tag="x", use_cache=False)
    llm.complete("s", "u", tag="x")
    assert t.calls == 2


def test_llm_params_unknown_key_raises():
    t = Fake()
    with pytest.raises(ValueError, match="top_k"):
        mk(t).complete("s", "u", tag="x", params={"top_k": 5})
    assert t.calls == 0


def test_llm_params_in_cache_key():
    t = Fake()
    llm = mk(t)
    llm.complete("s", "u", tag="x", params={"temperature": 0.1})
    llm.complete("s", "u", tag="x", params={"temperature": 0.9})
    llm.complete("s", "u", tag="x", params={"temperature": 0.9})
    assert t.calls == 2
    assert t.params == [{"temperature": 0.1}, {"temperature": 0.9}]


def test_llm_finish_reason_from_transport():
    llm = LLM(SPEC, tracker=tr(), transport=lambda *a: ("x", 1, 1, "length"), sleep=lambda s: None)
    assert llm.complete("s", "u", tag="x").finish_reason == "length"


def test_anthropic_transport_drops_temperature(monkeypatch):
    import types

    import anthropic

    from navigator.llm import default_transport

    seen = []

    class FakeClient:
        class messages:
            @staticmethod
            def create(**kw):
                seen.append(kw)
                return types.SimpleNamespace(
                    content=[types.SimpleNamespace(type="text", text="ok")],
                    usage=types.SimpleNamespace(input_tokens=1, output_tokens=2), stop_reason="end_turn")

    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    spec = ModelSpec(provider="anthropic", model="m", training_cutoff="2024-06-01",
                     input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)
    out = default_transport(spec, "sys", "usr", None, {"temperature": 0, "max_tokens": 50, "stop": "END"})
    assert out[0] == "ok"
    assert len(seen) == 1
    assert "temperature" not in seen[0]
    assert seen[0]["max_tokens"] == 50 and seen[0]["system"] == "sys" and seen[0]["stop_sequences"] == ["END"]
    assert seen[0]["messages"] == [{"role": "user", "content": "usr"}]
    assert seen[0]["thinking"] == {"type": "disabled"}  # E-L12: hidden thinking ate the small judge budget
