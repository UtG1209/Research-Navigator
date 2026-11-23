import hashlib
import re
from datetime import date

import numpy as np
import pytest

from navigator.scoring import matcher
from navigator.scoring.metrics import false_gap_rate, score_system, specificity
from navigator.scoring.null_baselines import null_gaps
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Gap, Paper, Scores
from tests.test_judge import FakeJudge, ids_titles


class HashEmb:
    model_key = "hash@1"

    def embed(self, texts):
        return np.array([[b + 1 for b in hashlib.sha256(t.encode()).digest()[:8]] for t in texts], dtype=float)


@pytest.fixture(autouse=True)
def _tmp_embed_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(matcher, "DEFAULT_CACHE", tmp_path / "emb.sqlite")


def pool(prefix, n=20):
    return [Paper(id=f"{prefix}{i}", title=f"{prefix} paper {i}", abstract="abs", published=date(2025, 9, 1),
                  source="x") for i in range(n)]


def gap_score_judge(score_for):
    """Every candidate gets score_for(gap_text, title); None means reply garbage for that call."""
    def reply(user):
        gap = re.search(r"<gap>(.*?)</gap>", user, re.S).group(1)
        pairs = ids_titles(user)
        vals = [score_for(gap, t) for _, t in pairs]
        if any(v is None for v in vals):
            return "garbage"
        return "{" + ", ".join(f'"{i}": {v}' for (i, _), v in zip(pairs, vals)) + "}"
    return FakeJudge(reply)


E = HashEmb()


def test_failed_gaps_counted_not_zero():
    gaps = [Gap(text="g4", rank=1), Gap(text="g8", rank=2), Gap(text="bad", rank=3)]
    fake = gap_score_judge(lambda g, t: None if g == "bad" else int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.n_gaps == 3 and s.n_failed == 1
    assert s.mean_match == 6.0  # failed gap excluded, never scored as 0
    assert s.hit_rate == 0.5  # hits / ok gaps
    assert len(fake.calls) == 4  # one per ok gap, two for the failed one


def test_hit_rate_boundary_at_threshold():
    gaps = [Gap(text="g7", rank=1), Gap(text="g6", rank=2)]
    fake = gap_score_judge(lambda g, t: int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.hit_rate == 0.5 and s.mean_match == 6.5


def test_best_is_max_over_candidates():
    fake = gap_score_judge(lambda g, t: 9 if t == "t paper 3" else 2)
    s = score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t", 25)}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert len(ids_titles(fake.calls[0]["user"])) == 20  # top 20 of 25
    assert s.mean_match in (9.0, 2.0)  # depends on whether paper 3 is in the top 20; check it directly
    shown = {t for _, t in ids_titles(fake.calls[0]["user"])}
    assert s.mean_match == (9.0 if "t paper 3" in shown else 2.0)


def test_pool_under_20_topic_excluded_no_llm_calls():
    fake = gap_score_judge(lambda g, t: 5)
    out = score_system({"small": [Gap(text="g", rank=1)], "ok": [Gap(text="g", rank=1)]},
                       {"small": pool("s", 19), "ok": pool("o")}, fake, 7, embedder=E, require_frozen=False)
    assert out["small"].excluded and "19" in out["small"].excluded_reason
    assert out["small"].mean_match is None and out["small"].hit_rate is None
    assert not out["ok"].excluded and len(fake.calls) == 1
    assert all("s paper" not in c["user"] for c in fake.calls)


def test_scores_optional_fields_none_when_not_computed():
    fake = gap_score_judge(lambda g, t: 5)
    s = score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.false_gap_rate is None and s.specificity is None and s.excluded is False
    assert Scores(n_gaps=0, n_failed=0).mean_match is None


def test_score_system_forbidden_in_agent(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    fake = gap_score_judge(lambda g, t: 5)
    for call in (lambda: score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False),
                 lambda: false_gap_rate([Gap(text="g", rank=1)], None, fake, 7, embedder=E, require_frozen=False),
                 lambda: specificity([Gap(text="g", rank=1)], {"a": pool("a")}, fake, 7, own_topic="t", embedder=E, require_frozen=False),
                 lambda: null_gaps("t", [])):
        with pytest.raises(ForbiddenInAgent):
            call()
    assert fake.calls == []


class FakePast:
    def __init__(self, papers):
        self.papers, self.queries = papers, []

    def search(self, query, limit=20, stage=None):
        self.queries.append((query, limit, stage))
        return self.papers[:limit]


def test_false_gap_rate_counts_hits_over_gaps():
    gaps = [Gap(text=f"g{s}", rank=i) for i, s in enumerate([8, 7, 3, 2], 1)]
    past = FakePast(pool("old", 30))
    fake = gap_score_judge(lambda g, t: int(g[1:]))
    assert false_gap_rate(gaps, past, fake, 7, embedder=E, require_frozen=False) == 0.5
    assert [q for q, _, _ in past.queries] == ["g8", "g7", "g3", "g2"]  # query is the gap text
    assert all(st is None for _, _, st in past.queries)  # no agent trace events from scoring
    assert len(fake.calls) == 4 and all(len(ids_titles(c["user"])) == 20 for c in fake.calls)


def test_false_gap_rate_none_when_no_ok_gap():
    fake = gap_score_judge(lambda g, t: None)
    assert false_gap_rate([Gap(text="g", rank=1)], FakePast(pool("old")), fake, 7, embedder=E, require_frozen=False) is None


def test_specificity_uses_other_topics_only_max_three():
    pools = {t: pool(t) for t in ("a", "b", "c", "d", "e")}
    # g_e hits only topic e (4th other, not used); g_d hits d; g_b hits only own topic b (excluded)
    hit_in = {"g_e": "e", "g_d": "d", "g_b": "b"}
    fake = gap_score_judge(lambda g, t: 9 if t.startswith(hit_in[g] + " ") else 2)
    gaps = [Gap(text=g, rank=i) for i, g in enumerate(hit_in, 1)]
    s = specificity(gaps, pools, fake, 7, embedder=E, own_topic="b", require_frozen=False)
    assert s == pytest.approx(1 - 1 / 3)
    seen = {t.split()[0] for c in fake.calls for _, t in ids_titles(c["user"])}
    assert seen == {"a", "c", "d"}
    # g_e: a, c, d (3 calls); g_d: a, c, d (stops at hit, 3 calls); g_b: 3 calls
    assert len(fake.calls) == 9


def test_specificity_stops_at_first_hit():
    pools = {t: pool(t) for t in ("a", "c", "d")}
    fake = gap_score_judge(lambda g, t: 9)
    assert specificity([Gap(text="g", rank=1)], pools, fake, 7, own_topic="z", embedder=E, require_frozen=False) == 0.0
    assert len(fake.calls) == 1


def test_null_baselines_built_from_other_topics():
    other = [Gap(text=f"other {i}", rank=i) for i in range(1, 13)]
    n = null_gaps("graph neural networks", other)
    assert set(n) == {"other_topic", "restate_topic"}
    assert n["other_topic"] == other[:10]
    assert n["restate_topic"] == [Gap(text="Open problems in graph neural networks", rank=1)]
    assert re.search("graph neural networks", n["restate_topic"][0].text)


def test_specificity_requires_own_topic():
    with pytest.raises(TypeError):
        specificity([Gap(text="g", rank=1)], {"a": pool("a")}, gap_score_judge(lambda g, t: 5), 7, embedder=E)


def test_failure_share_computed():
    gaps = [Gap(text="g4", rank=1), Gap(text="g8", rank=2), Gap(text="bad", rank=3), Gap(text="bad2", rank=4)]
    fake = gap_score_judge(lambda g, t: None if g.startswith("bad") else int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.failure_share == 0.5


def test_penalized_mean_counts_failed_as_1():
    gaps = [Gap(text="g4", rank=1), Gap(text="g8", rank=2), Gap(text="bad", rank=3)]
    fake = gap_score_judge(lambda g, t: None if g == "bad" else int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False, expected_gaps=3)["t"]
    assert s.mean_match_penalized == pytest.approx((4 + 8 + 1) / 3)


def test_penalized_mean_counts_missing_gaps_as_1():
    gaps = [Gap(text="g9", rank=1), Gap(text="g7", rank=2)]
    fake = gap_score_judge(lambda g, t: int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]  # expected_gaps defaults to 10
    assert s.mean_match_penalized == pytest.approx((9 + 7 + 8 * 1) / 10)
    assert s.n_gaps == 2


def test_primary_mean_unchanged_by_penalty_fields():
    gaps = [Gap(text="g9", rank=1), Gap(text="bad", rank=2)]
    fake = gap_score_judge(lambda g, t: None if g == "bad" else int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.mean_match == 9.0 and s.hit_rate == 1.0 and s.n_failed == 1
    assert s.mean_match_penalized == pytest.approx((9 + 9 * 1) / 10)
    assert Scores(n_gaps=0, n_failed=0).failure_share is None
    assert Scores(n_gaps=0, n_failed=0).mean_match_penalized is None


def test_gap_empty_after_cleaning_counted_failed_in_score_system():
    gaps = [Gap(text="g8", rank=1), Gap(text="<></>", rank=2)]
    fake = gap_score_judge(lambda g, t: int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False, expected_gaps=2)["t"]
    assert s.n_gaps == 2 and s.n_failed == 1 and s.mean_match == 8.0 and len(fake.calls) == 1
    assert s.mean_match_penalized == pytest.approx((8 + 1) / 2)


def test_has_content_computed_once_per_gap(monkeypatch):
    from navigator.scoring import judge, metrics
    calls = []
    real = judge.has_content

    def counting(text):
        calls.append(text)
        return real(text)
    monkeypatch.setattr(judge, "has_content", counting)
    monkeypatch.setattr(metrics, "has_content", counting)
    gaps = [Gap(text="g8", rank=1), Gap(text="g5", rank=2), Gap(text="<></>", rank=3)]
    fake = gap_score_judge(lambda g, t: int(g[1:]))
    score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)
    assert sorted(calls) == sorted(g.text for g in gaps) and len(fake.calls) == 2


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    """A frozen record for the real judge files in a temp path; returns a fake judge whose spec matches it."""
    from types import SimpleNamespace

    from navigator.scoring import freeze, judge
    monkeypatch.setattr(freeze, "FROZEN_PATH", tmp_path / "frozen.json")

    def make(mode="pair", threshold=7):
        freeze.freeze_judge(prompt_path=judge.PROMPT_PATH, mode=mode, threshold=threshold, model="m",
                            provider="anthropic")
    fake = gap_score_judge(lambda g, t: 5)
    fake.spec = SimpleNamespace(model="m", provider="anthropic")
    return make, fake


def test_score_system_requires_frozen_by_default(frozen):
    from navigator.scoring import freeze
    make, fake = frozen
    args = ({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7)
    with pytest.raises(freeze.JudgeNotFrozen):
        score_system(*args, embedder=E)
    make("pair", 7)
    with pytest.raises(freeze.FrozenMismatch):
        score_system(*args, embedder=E, mode="array")  # differs from the frozen "pair"
    with pytest.raises(freeze.FrozenMismatch):
        score_system(*args[:3], 6, embedder=E)  # threshold differs from the frozen 7
    fake.spec.model = "other"
    with pytest.raises(freeze.FrozenMismatch):
        score_system(*args, embedder=E)  # judge model differs
    fake.spec.model = "m"
    assert fake.calls == []
    assert score_system(*args, embedder=E)["t"].mean_match == 5.0


def test_false_gap_rate_requires_frozen_by_default(frozen):
    from navigator.scoring import freeze
    make, fake = frozen
    with pytest.raises(freeze.JudgeNotFrozen):
        false_gap_rate([Gap(text="g", rank=1)], FakePast(pool("old")), fake, 7, embedder=E)
    make("array", 7)
    with pytest.raises(freeze.FrozenMismatch):
        false_gap_rate([Gap(text="g", rank=1)], FakePast(pool("old")), fake, 7, embedder=E, mode="pair")
    assert fake.calls == []


def test_specificity_requires_frozen_by_default(frozen):
    from navigator.scoring import freeze
    make, fake = frozen
    with pytest.raises(freeze.JudgeNotFrozen):
        specificity([Gap(text="g", rank=1)], {"a": pool("a")}, fake, 7, own_topic="t", embedder=E)
    make("array", 7)
    with pytest.raises(freeze.FrozenMismatch):
        specificity([Gap(text="g", rank=1)], {"a": pool("a")}, fake, 6, own_topic="t", embedder=E)
    assert fake.calls == []


def test_metrics_use_frozen_mode_and_threshold_by_default(frozen):
    make, fake = frozen
    make("pair", 5)  # judge always says 5: a hit only at the frozen threshold 5
    s = score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, embedder=E)["t"]
    assert s.hit_rate == 1.0
    assert len(fake.calls) == 20  # pair mode: one call per candidate
    n = len(fake.calls)
    assert false_gap_rate([Gap(text="g", rank=1)], FakePast(pool("old")), fake, embedder=E) == 1.0
    assert specificity([Gap(text="g", rank=1)], {"a": pool("a")}, fake, own_topic="t", embedder=E) == 0.0
    assert len(fake.calls) == n + 40
    with pytest.raises(ValueError):  # unfrozen dev use must say which threshold
        score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, embedder=E, require_frozen=False)


# ---------------- Task 21 Group C ----------------

def test_C1_score_system_refuses_judge_of_agent_provider():
    from types import SimpleNamespace
    from navigator.scoring.metrics import JudgeIsAgentProvider
    fake = gap_score_judge(lambda g, t: 5)
    fake.spec = SimpleNamespace(provider="groq", model="m")
    with pytest.raises(JudgeIsAgentProvider, match="different provider"):
        score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False,
                     agent_provider="groq")
    with pytest.raises(JudgeIsAgentProvider):  # default: base.yaml's agent provider (groq)
        score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)
    assert fake.calls == []
    fake.spec = SimpleNamespace(provider="anthropic", model="m")
    assert score_system({"t": [Gap(text="g", rank=1)]}, {"t": pool("t")}, fake, 7, embedder=E,
                        require_frozen=False)["t"].n_gaps == 1


def test_C1_judge_checked_is_private():
    from navigator.scoring import judge as judge_mod
    assert not hasattr(judge_mod, "judge_checked") and hasattr(judge_mod, "_judge_checked")


def test_C1_ok_but_no_candidates_reported_separately(monkeypatch):
    from navigator.scoring import metrics
    real = metrics.top_k_similar
    monkeypatch.setattr(metrics, "top_k_similar", lambda g, p, k, embedder=None: [] if g.text == "g0" else
                        real(g, p, k, embedder=embedder))
    gaps = [Gap(text="g0", rank=1), Gap(text="g6", rank=2), Gap(text="bad", rank=3)]
    fake = gap_score_judge(lambda g, t: None if g == "bad" else int(g[1:]))
    s = score_system({"t": gaps}, {"t": pool("t")}, fake, 7, embedder=E, require_frozen=False)["t"]
    assert s.n_no_candidates == 1 and s.n_failed == 1 and s.mean_match == 6.0
    assert Scores(n_gaps=1, n_failed=0).n_no_candidates is None  # old files: not recorded
