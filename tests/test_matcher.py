import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from navigator.scoring.matcher import SpecterEmbedder, paper_text, top_k_similar
from navigator.search.sources import ForbiddenInAgent
from navigator.types import Gap, Paper


class Fake:
    model_key = "fake@1"

    def __init__(self, vecs: dict[str, list[float]]):
        self.vecs, self.calls = vecs, []

    def embed(self, texts):
        self.calls.extend(texts)
        v = np.array([self.vecs[t] for t in texts], dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def P(id, title="t", abstract="a"):
    return Paper(id=id, title=title, abstract=abstract, published=date(2025, 1, 1), source="x")


G = Gap(text="gap", rank=1)


def fake_for(papers_vecs):
    vecs = {"gap": [1, 0]}
    for p, v in papers_vecs:
        vecs[paper_text(p)] = v
    return Fake(vecs)


def run(pool, vecs, tmp_path, k=20, gap=G):
    return top_k_similar(gap, pool, k, embedder=fake_for(zip(pool, vecs)), cache_path=tmp_path / "c.sqlite")


def test_returns_k_most_similar_in_order(tmp_path):
    pool = [P("a", "ta"), P("b", "tb"), P("c", "tc"), P("d", "td")]
    out = run(pool, [[0, 1], [1, 1], [1, 0], [2, 1]], tmp_path, k=3)
    assert [p.id for p in out] == ["c", "d", "b"]


def test_small_pool_returns_all(tmp_path):
    pool = [P("a", "ta"), P("b", "tb")]
    assert [p.id for p in run(pool, [[0, 1], [1, 0]], tmp_path)] == ["b", "a"]


def test_empty_pool_returns_empty(tmp_path):
    assert run([], [], tmp_path) == []


def test_ties_broken_by_id(tmp_path):
    pool = [P("z", "tz"), P("a", "ta"), P("m", "tm")]
    assert [p.id for p in run(pool, [[1, 0]] * 3, tmp_path)] == ["a", "m", "z"]


def test_embedding_cached_per_paper_id(tmp_path):
    pool = [P("a", "ta")]
    emb = fake_for([(pool[0], [1, 1])])
    for _ in range(2):
        top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert emb.calls.count(paper_text(pool[0])) == 1


def test_empty_gap_text_raises(tmp_path):
    with pytest.raises(ValueError):
        run([P("a")], [[1, 0]], tmp_path, gap=Gap(text="  ", rank=1))


def test_blank_paper_skipped(tmp_path, caplog):
    pool = [P("blank", "", ""), P("a", "ta")]
    emb = fake_for([(pool[1], [1, 0])])
    out = top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == ["a"] and "blank" in caplog.text


def test_forbidden_in_agent(tmp_path, monkeypatch):
    monkeypatch.setenv("NAVIGATOR_AGENT", "1")
    with pytest.raises(ForbiddenInAgent):
        run([P("a")], [[1, 0]], tmp_path)
    with pytest.raises(ForbiddenInAgent):
        SpecterEmbedder().embed(["x"])


def test_changed_text_same_id_reembeds(tmp_path):
    a1, a2 = P("a", "old"), P("a", "new")
    emb = fake_for([(a1, [1, 0]), (a2, [1, 1])])
    for p in (a1, a2):
        top_k_similar(G, [p], embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert len(emb.calls) - emb.calls.count("gap") == 2


def test_cross_model_key_does_not_share_cache(tmp_path):
    p = P("a", "ta")
    e1, e2 = fake_for([(p, [1, 0])]), fake_for([(p, [1, 0])])
    e2.model_key = "fake@2"
    for e in (e1, e2):
        top_k_similar(G, [p], embedder=e, cache_path=tmp_path / "c.sqlite")
    assert paper_text(p) in e1.calls and paper_text(p) in e2.calls


def test_unnormalised_embedder_output_gives_cosine_ranking(tmp_path):
    pool = [P("a", "ta"), P("b", "tb")]
    emb = fake_for([(pool[0], [10, 10]), (pool[1], [1, 0.2])])
    emb.embed = lambda texts, f=emb.vecs: np.array([f[t] for t in texts], dtype=float)  # raw, not normalised
    out = top_k_similar(G, pool, embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == ["b", "a"]


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 1]])
def test_bad_vector_paper_skipped(tmp_path, bad, caplog):
    pool = [P("bad", "tb"), P("a", "ta")]
    out = run(pool, [bad, [1, 0]], tmp_path)
    assert [p.id for p in out] == ["a"] and "bad" in caplog.text


@pytest.mark.parametrize("bad", [[0, 0], [float("nan"), 1]])
def test_bad_vector_gap_raises(tmp_path, bad):
    emb = Fake({"gap": bad, paper_text(P("a")): [1, 0]})
    emb.embed = lambda texts, f=emb.vecs: np.array([f[t] for t in texts], dtype=float)
    with pytest.raises(ValueError):
        top_k_similar(G, [P("a")], embedder=emb, cache_path=tmp_path / "c.sqlite")


def test_k_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        run([P("a")], [[1, 0]], tmp_path, k=0)


def test_duplicate_ids_deduped_and_embedded_once(tmp_path):
    p = P("a", "ta")
    emb = fake_for([(p, [1, 0])])
    out = top_k_similar(G, [p, p.model_copy()], embedder=emb, cache_path=tmp_path / "c.sqlite")
    assert [x.id for x in out] == ["a"] and emb.calls.count(paper_text(p)) == 1


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="set RUN_SLOW=1 to download the real model")
def test_real_model_matches_pinned_fixture(tmp_path):
    fx = json.loads((Path(__file__).parent / "fixtures" / "specter_pinned.json").read_text())
    pool = [Paper(published=date(2025, 1, 1), source="x", **p) for p in fx["papers"]]
    out = top_k_similar(Gap(text=fx["gap"], rank=1), pool, 3, cache_path=tmp_path / "c.sqlite")
    assert [p.id for p in out] == fx["expected_ranking"]
