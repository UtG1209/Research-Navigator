import re
from datetime import date

import pytest

from navigator.scoring import judge
from navigator.scoring.judge import PROMPT_VERSION, judge_gap, render
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Gap, Paper


class R:
    def __init__(self, text):
        self.text = text


class FakeJudge:
    """reply(user) -> text; may return malformed output. Records every call."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def complete(self, system, user, *, tag, use_cache=True, seed=None, params=None, **kw):
        self.calls.append({"system": system, "user": user, "tag": tag, "use_cache": use_cache,
                           "seed": seed, "params": params})
        out = self.reply(user) if callable(self.reply) else self.reply[len(self.calls) - 1]
        return R(out)


def ids_titles(user):
    return re.findall(r"id: (c\d+)\ntitle: (.*)", user)


def by_title(scores: dict[str, int]):
    """Fake that scores each candidate by its title (title -> score)."""
    return lambda user: "{" + ", ".join(f'"{i}": {scores[t]}' for i, t in ids_titles(user)) + "}"


def P(id, title=None, abstract="abs", published=date(2025, 9, 3)):
    return Paper(id=id, title=title or f"title {id}", abstract=abstract, published=published, source="x")


G = Gap(text="Robust calibration of sparse sensors", rank=1)
CANDS = [P("p1"), P("p2"), P("p3")]
SC = {"title p1": 3, "title p2": 9, "title p3": 5}


def test_scores_parsed_best_is_max():
    fake = FakeJudge(by_title(SC))
    r = judge_gap(G, CANDS, fake)
    assert r.ok and r.best == 9 and r.scores == {"p1": 3, "p2": 9, "p3": 5}
    assert r.prompt_version == PROMPT_VERSION and r.mode == "array"
    assert len(fake.calls) == 1
    c = fake.calls[0]
    assert c["tag"] == "judge" and c["use_cache"] is True and c["params"]["temperature"] == 0


def test_malformed_retries_once_then_not_ok():
    fake = FakeJudge(["not json", '{"c1": 3'])
    r = judge_gap(G, CANDS, fake)
    assert not r.ok and r.best is None and len(fake.calls) == 2
    assert fake.calls[0]["seed"] != fake.calls[1]["seed"]  # retry must not hit the cached bad reply


def test_malformed_then_good_retry_ok():
    good = by_title(SC)
    fake = FakeJudge(lambda u: "garbage" if len(fake.calls) == 1 else good(u))
    r = judge_gap(G, CANDS, fake)
    assert r.ok and r.best == 9 and len(fake.calls) == 2


@pytest.mark.parametrize("bad", [0, 11, -1])
def test_out_of_range_rejected(bad):
    fake = FakeJudge(by_title({**SC, "title p1": bad}))
    r = judge_gap(G, CANDS, fake)
    assert not r.ok and r.best is None and len(fake.calls) == 2


@pytest.mark.parametrize("bad", ["true", "7.0", "7.5", '"7"', "null"])
def test_bool_and_float_scores_rejected(bad):
    fake = FakeJudge(lambda u: "{" + ", ".join(
        f'"{i}": {bad if t == "title p1" else 5}' for i, t in ids_titles(u)) + "}")
    r = judge_gap(G, CANDS, fake)
    assert not r.ok and len(fake.calls) == 2


def test_missing_candidate_id_is_malformed():
    fake = FakeJudge(lambda u: "{" + ", ".join(f'"{i}": 5' for i, _ in ids_titles(u)[:-1]) + "}")
    assert not judge_gap(G, CANDS, fake).ok and len(fake.calls) == 2
    extra = FakeJudge(lambda u: '{"c1": 5, "c2": 5, "c3": 5, "c4": 5}')
    assert not judge_gap(G, CANDS, extra).ok
    dup = FakeJudge(lambda u: '{"c1": 5, "c2": 5, "c3": 5, "c3": 6}')
    assert not judge_gap(G, CANDS, dup).ok
    arr = FakeJudge(lambda u: "[5, 5, 5]")
    assert not judge_gap(G, CANDS, arr).ok


def test_code_fence_tolerated():
    fake = FakeJudge(lambda u: "```json\n" + by_title(SC)(u) + "\n```")
    assert judge_gap(G, CANDS, fake).ok


def test_order_shuffle_deterministic():
    many = [P(f"p{i:02d}") for i in range(20)]
    orders = []
    for cands in (many, list(reversed(many))):
        fake = FakeJudge(lambda u: "{" + ", ".join(f'"{i}": 5' for i, _ in ids_titles(u)) + "}")
        judge_gap(G, cands, fake)
        orders.append([t for _, t in ids_titles(fake.calls[0]["user"])])
    assert orders[0] == orders[1]  # same gap and ids -> same order, whatever the input order
    assert orders[0] != [p.title for p in many]  # actually shuffled
    fake = FakeJudge(lambda u: "{" + ", ".join(f'"{i}": 5' for i, _ in ids_titles(u)) + "}")
    judge_gap(Gap(text="another gap", rank=1), many, fake)
    assert [t for _, t in ids_titles(fake.calls[0]["user"])] != orders[0]


def test_empty_candidates_no_llm_call():
    fake = FakeJudge(["x"])
    r = judge_gap(G, [], fake)
    assert r.ok and r.best is None and r.scores == {} and fake.calls == []


def test_judge_forbidden_in_agent(monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    fake = FakeJudge(by_title(SC))
    with pytest.raises(ForbiddenInAgent):
        judge_gap(G, CANDS, fake)
    with pytest.raises(ForbiddenInAgent):
        render(G, CANDS)
    assert fake.calls == []


def test_array_mode_one_call_per_gap():
    fake = FakeJudge(by_title(SC))
    judge_gap(G, CANDS, fake, mode="array")
    judge_gap(Gap(text="second gap", rank=2), CANDS, fake, mode="array")
    assert len(fake.calls) == 2


def test_pair_mode_one_call_per_candidate():
    fake = FakeJudge(by_title(SC))
    r = judge_gap(G, CANDS, fake, mode="pair")
    assert len(fake.calls) == 3 and all(len(ids_titles(c["user"])) == 1 for c in fake.calls)
    assert r.ok and r.mode == "pair" and r.best == 9 and r.scores == {"p1": 3, "p2": 9, "p3": 5}


def test_pair_mode_one_failed_candidate_not_ok():
    good = by_title(SC)
    fake = FakeJudge(lambda u: "bad" if "title p2" in u else good(u))
    r = judge_gap(G, CANDS, fake, mode="pair")
    assert not r.ok and r.best is None
    p2 = [i for i, c in enumerate(fake.calls) if "title p2" in c["user"]]
    assert len(p2) == 2 and p2[-1] == len(fake.calls) - 1  # p2 retried once, then stop (saves credits)


def test_prompt_does_not_leak_T_or_system():
    cands = [P("arxiv:2509.01234", "Sparse sensing", "x" * 3000, published=date(2025, 9, 3))]
    system, user = render(G, cands)
    text = system + "\n" + user
    assert not re.search(r"\b(19|20)\d{2}\b", text)  # no year or date
    assert not re.search(r"\d{4}-\d{2}-\d{2}", text)
    assert "2509" not in text  # real paper ids are replaced by local ids
    assert not re.search(r"\b[SABC]\b", text)  # no system letter
    for w in ("cutoff", "system", "arc", "study", "navigator", "agent", "baseline"):
        assert not re.search(rf"\b{w}", text.lower()), w
    assert "x" * 1200 in user and "x" * 1201 not in user  # abstract clipped to 1200
    assert G.text in user and "Sparse sensing" in user


def test_prompt_version_from_header():
    assert PROMPT_VERSION and judge.PROMPT_PATH.read_text().splitlines()[0].endswith(PROMPT_VERSION)
